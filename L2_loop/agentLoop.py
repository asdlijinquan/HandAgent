#!/usr/bin/env python3
"""
HandAgent L2 - 极简裸奔 Agent 底座（零 Agent 框架依赖）

不引入任何 Agent 框架，只基于最基础的 OpenAI Chat Completions API，
亲手搭建一个生产级 Agent 必须具备的 5 个最小核心闭环模块：

    1. 主循环（Agent Loop）      : 驱动“思考 -> 调用工具 -> 观察结果”循环，直到模型主动终止
    2. Tool Schema 定义与参数校验 : 严格按 JSON Schema 校验工具名、必填项、类型、范围与多余字段
    3. 报错自愈（Self-Healing）   : 将可控异常包装为结构化 JSON 喂回模型，引导其自主修正参数或策略
    4. 步数与 Token 预算熔断      : 监控单轮步数、累计 Token 消耗、连续报错次数，超限强制熔断止损
    5. 手动上下文裁剪（Pruning）  : 软折叠历史工具输出 + 按原子轮次硬淘汰旧消息，防止撑爆窗口与孤儿 tool 报错

核心闭环示意：
    +--------+    +--------------+    +--------------+    +---------+
    |  User  | -> | 手动上下文裁剪 | -> | 步数/Token熔断 | -> | LLM API |
    +--------+    +--------------+    +--------------+    +----+----+
                         ^                                     |
                         |  结构化结果 / 可控异常自愈回传          | tool_calls
                         |                                     v
                  +------+-------+                     +---------------+
                  |   工具执行    | <------------------ | Schema参数校验 |
                  +--------------+                     +---------------+

使用方式：
    pip install openai python-dotenv
    python agentLoop.py  # 自动从当前或上级目录的 .env 读取 AGNES_API_KEY
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import readline

    # macOS 的 libedit 在处理中文输入时存在退格错位问题，以下四行用于修复
    readline.parse_and_bind("set bind-tty-special-chars off")
    readline.parse_and_bind("set input-meta on")
    readline.parse_and_bind("set output-meta on")
    readline.parse_and_bind("set convert-meta off")
except ImportError:
    pass

from dotenv import load_dotenv
from openai import APIError, OpenAI

# ============================================================================
# 1. 基础配置与模型客户端初始化
# ============================================================================

load_dotenv(override=True)

API_KEY = os.getenv("AGNES_API_KEY")
if not API_KEY:
    raise ValueError("未读取到 AGNES_API_KEY，请检查 .env 文件路径和变量名")

BASE_URL = os.getenv("AGNES_BASE_URL", "https://api.agnes-ai.cn/v1")
MODEL = os.getenv("MODEL_ID", "agnes-3.0-flash")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

WORKDIR = Path.cwd().resolve()
SYSTEM_PROMPT = (
    f"You are a coding agent working in {WORKDIR}. "
    "Use the provided tools to inspect files, edit code, and run commands. "
    "When a tool returns ok=false, read error_type/message/hint carefully and fix your next call. "
    "Be concise and act directly."
)

# ── 运行护栏与上下文裁剪默认参数（可通过环境变量覆盖） ─────────────────────────
MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "12"))                # 单次提问最大思考/工具步数
MAX_TOKEN_BUDGET = int(os.getenv("AGENT_MAX_TOKENS", "60000"))     # 单次提问最大 Token 消耗预算
MAX_CONSECUTIVE_ERRORS = int(os.getenv("AGENT_MAX_ERRORS", "4"))   # 连续报错熔断阈值（防死循环）
MAX_CONTEXT_TOKENS = int(os.getenv("AGENT_MAX_CTX_TOKENS", "12000"))  # 发给模型前的上下文 Token 上限
MAX_TOOL_OUTPUT_CHARS = 8000                                       # 单次工具输出最大保留字符数
FOLD_TOOL_OUTPUT_THRESHOLD = 300                                   # 历史旧工具输出超过该长度则优先折叠


# ============================================================================
# 2. Tool Schema 定义与原生参数校验器
# ============================================================================

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "在当前工作目录执行一条 shell 命令并返回退出码、标准输出与标准错误。",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "minLength": 1,
                        "description": "要执行的非空 shell 命令。",
                    },
                    "timeout": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 120,
                        "description": "超时时间（秒），范围 1~120，默认 30。",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取指定文本文件的内容，支持按行号范围读取。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "相对或绝对文件路径。",
                    },
                    "start_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "起始行号（从 1 开始，包含），默认 1。",
                    },
                    "end_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "结束行号（包含），不传则读到文件末尾。",
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "向指定路径写入文本文件（若父目录不存在会自动创建）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "minLength": 1,
                        "description": "目标文件路径。",
                    },
                    "content": {
                        "type": "string",
                        "description": "要写入的完整文本内容。",
                    },
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
]

# 工具名 -> 参数 JSON Schema 索引，便于运行时快速查表校验
TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    t["function"]["name"]: t["function"]["parameters"] for t in TOOLS
}


def make_tool_ok(data: Any) -> dict[str, Any]:
    """统一成功返回信封，保持工具响应格式一致。"""
    return {"ok": True, "data": data}


def make_tool_error(
    error_type: str,
    message: str,
    hint: str,
    *,
    recoverable: bool = True,
    details: Any = None,
) -> dict[str, Any]:
    """
    统一可控异常返回信封（报错自愈的核心）。
    相比直接把 traceback 抛崩溃或只返回模糊字符串，结构化的 error_type + hint
    能让模型明确知道“错在哪、能不能修、下一轮该怎么改”。
    """
    payload: dict[str, Any] = {
        "ok": False,
        "error_type": error_type,
        "message": message,
        "recoverable": recoverable,
        "hint": hint,
    }
    if details is not None:
        payload["details"] = details
    return payload


def _check_json_type(value: Any, expected: str) -> bool:
    """原生 JSON Schema 基础类型检查（注意 Python 中 bool 是 int 子类，需单独排除）。"""
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return True


def validate_tool_call(
    tool_name: str, raw_arguments: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """
    依据 TOOLS 的 JSON Schema 对模型生成的工具调用进行严格参数校验。
    返回 (validated_args, error_payload)：校验通过时 error_payload 为 None。
    """
    # 1) 校验工具是否存在（防模型幻觉出不存在的工具名）
    if tool_name not in TOOL_SCHEMAS:
        return None, make_tool_error(
            "tool_not_found",
            f"未知工具 '{tool_name}'。",
            f"请仅从可用工具中选择：{', '.join(TOOL_SCHEMAS.keys())}",
        )

    # 2) 解析 JSON 参数字符串（防模型输出截断或非法 JSON）
    try:
        args = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as e:
        return None, make_tool_error(
            "invalid_json",
            f"工具参数不是合法 JSON：{e}",
            "请确保 arguments 是严格合法的 JSON 对象字符串，特别注意引号与反斜杠转义。",
        )

    if not isinstance(args, dict):
        return None, make_tool_error(
            "validation_error",
            f"参数顶层必须是 JSON object，实际收到 {type(args).__name__}。",
            "请以 JSON 对象格式传递命名参数。",
        )

    schema = TOOL_SCHEMAS[tool_name]
    props: dict[str, dict[str, Any]] = schema.get("properties", {})
    required: list[str] = schema.get("required", [])
    errors: list[str] = []

    # 3) 校验必填字段
    for req_key in required:
        if req_key not in args or args[req_key] is None:
            errors.append(f"缺少必填参数 '{req_key}'")

    # 4) 校验多余字段（防止模型把参数名拼错却静默忽略）
    if schema.get("additionalProperties") is False:
        unknown_keys = [k for k in args if k not in props]
        if unknown_keys:
            errors.append(
                f"存在未定义参数 {unknown_keys}，允许的参数为 {list(props.keys())}"
            )

    # 5) 逐字段校验类型与数值/长度边界
    for key, val in args.items():
        if key not in props:
            continue
        rule = props[key]
        expected_type = rule.get("type")
        if expected_type and not _check_json_type(val, expected_type):
            errors.append(
                f"参数 '{key}' 类型应为 {expected_type}，实际为 {type(val).__name__}"
            )
            continue
        if isinstance(val, str) and "minLength" in rule and len(val.strip()) < rule["minLength"]:
            errors.append(f"参数 '{key}' 不能为空（最小长度 {rule['minLength']}）")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            if "minimum" in rule and val < rule["minimum"]:
                errors.append(f"参数 '{key}' 不能小于 {rule['minimum']}，当前为 {val}")
            if "maximum" in rule and val > rule["maximum"]:
                errors.append(f"参数 '{key}' 不能大于 {rule['maximum']}，当前为 {val}")

    if errors:
        return None, make_tool_error(
            "validation_error",
            "参数校验失败：" + "；".join(errors),
            f"请严格对照工具 '{tool_name}' 的 Schema 修正参数后重试。",
            details={"expected_properties": list(props.keys()), "required": required},
        )

    return args, None


# ============================================================================
# 3. 工具实现与可控异常捕获（报错自愈执行层）
# ============================================================================

DANGEROUS_PATTERNS = (
    "rm -rf /",
    "rm -rf /*",
    "sudo ",
    "shutdown",
    "reboot",
    "> /dev/",
    "mkfs",
    "del /f /s /q c:\\",
)


def _truncate_text(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    """超长输出保留头尾，避免单次工具输出瞬间吃光整个上下文窗口。"""
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head
    omitted = len(text) - limit
    return f"{text[:head]}\n\n... [输出过长，中间已省略 {omitted} 字符] ...\n\n{text[-tail:]}"


def run_bash(command: str, timeout: int = 30) -> dict[str, Any]:
    """执行 shell 命令；将危险拦截、超时、非零退出码均转化为结构化可控异常。"""
    lowered = command.lower()
    if any(p in lowered for p in DANGEROUS_PATTERNS):
        return make_tool_error(
            "dangerous_command_blocked",
            f"高危命令已被安全护栏拦截：{command}",
            "请改用更安全、作用范围明确的命令。",
        )
    try:
        r = subprocess.run(
            command,
            shell=True,
            cwd=WORKDIR,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        return make_tool_error(
            "command_timeout",
            f"命令执行超过 {timeout}s 超时被终止。",
            "请缩小命令范围、加上非交互参数，或适当调大 timeout（最大 120s）后重试。",
            details={"partial_stdout": _truncate_text(str(e.stdout or ""), 1000)},
        )
    except OSError as e:
        return make_tool_error(
            "os_error",
            f"命令启动失败：{e}",
            "请检查命令语法或当前操作系统（Windows/Linux）是否支持该命令。",
        )

    stdout = _truncate_text(r.stdout.strip())
    stderr = _truncate_text(r.stderr.strip())
    if r.returncode != 0:
        # 命令返回非零状态码属于典型“可控异常”：连同 exit_code/stderr 一起喂回模型自愈
        return make_tool_error(
            "command_failed",
            f"命令执行失败，退出码 {r.returncode}。",
            "请阅读 stderr/stdout 定位原因（例如语法、路径或系统命令差异），修正后重试。",
            details={"exit_code": r.returncode, "stdout": stdout, "stderr": stderr},
        )

    return make_tool_ok(
        {
            "exit_code": 0,
            "stdout": stdout or "(no output)",
            "stderr": stderr,
        }
    )


def run_read_file(
    path: str, start_line: int = 1, end_line: int | None = None
) -> dict[str, Any]:
    """读取文本文件，支持按行范围切片，并将常见文件异常结构化反馈给模型。"""
    if end_line is not None and end_line < start_line:
        return make_tool_error(
            "validation_error",
            f"end_line ({end_line}) 不能小于 start_line ({start_line})。",
            "请确保 end_line >= start_line 后重新读取。",
        )

    target = Path(path)
    if not target.is_absolute():
        target = WORKDIR / target

    if not target.exists():
        return make_tool_error(
            "file_not_found",
            f"文件不存在：{target}",
            "请先用 bash 列出目录确认正确的文件路径。",
        )
    if target.is_dir():
        return make_tool_error(
            "is_directory",
            f"目标路径是目录而不是文件：{target}",
            "请使用 bash 列出目录内容，或传入具体文件路径。",
        )

    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        return make_tool_error(
            "io_error",
            f"读取文件失败：{e}",
            "请检查文件权限或路径是否正确。",
        )

    total_lines = len(lines)
    slice_end = total_lines if end_line is None else min(end_line, total_lines)
    selected = lines[start_line - 1 : slice_end]
    numbered = "\n".join(f"{start_line + i}: {line}" for i, line in enumerate(selected))
    return make_tool_ok(
        {
            "path": str(target),
            "total_lines": total_lines,
            "shown_range": [start_line, slice_end],
            "content": _truncate_text(numbered),
        }
    )


def run_write_file(path: str, content: str) -> dict[str, Any]:
    """写入文本文件；禁止覆盖敏感 .env 文件。"""
    target = Path(path)
    if not target.is_absolute():
        target = WORKDIR / target
    target = target.resolve()

    if target.name == ".env" or target.name.startswith(".env."):
        return make_tool_error(
            "permission_denied",
            f"安全护栏禁止修改环境密钥文件：{target.name}",
            "不要修改 .env 文件，请改写其他目标文件。",
        )

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except OSError as e:
        return make_tool_error(
            "io_error",
            f"写入文件失败：{e}",
            "请检查路径合法性与目录写权限后重试。",
        )

    return make_tool_ok({"path": str(target), "bytes_written": len(content.encode("utf-8"))})


TOOL_HANDLERS = {
    "bash": run_bash,
    "read_file": run_read_file,
    "write_file": run_write_file,
}


def execute_tool_call(tool_name: str, raw_arguments: str) -> dict[str, Any]:
    """统一入口：先过 Schema 参数校验，再分发到具体工具，并兜底捕获未预期异常。"""
    args, err = validate_tool_call(tool_name, raw_arguments)
    if err is not None:
        return err

    assert args is not None
    try:
        return TOOL_HANDLERS[tool_name](**args)
    except Exception as e:  # 兜底：任何工具内部异常都不直接崩掉主循环，而是结构化喂回模型
        return make_tool_error(
            "unexpected_tool_exception",
            f"工具 '{tool_name}' 内部发生异常：{type(e).__name__}: {e}",
            "请检查参数或尝试换一种方式完成任务。",
        )


# ============================================================================
# 4. 步数与 Token 预算熔断器（Budget & Circuit Breaker）
# ============================================================================


@dataclass
class BudgetGuard:
    """
    单次任务的预算与安全熔断器：
    - 步数上限：防止模型无限规划/反复调工具不收尾
    - Token 上限：防止长上下文 + 多步循环导致费用暴涨
    - 连续报错上限：当模型多次自愈失败陷入报错死循环时及时把它捞出来
    """

    max_steps: int = MAX_STEPS
    max_tokens: int = MAX_TOKEN_BUDGET
    max_consecutive_errors: int = MAX_CONSECUTIVE_ERRORS

    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    consecutive_errors: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def check_before_step(self) -> str | None:
        """每次发起 LLM 请求前检查是否触发熔断；未触发返回 None，触发返回原因。"""
        if self.steps >= self.max_steps:
            return f"触发步数熔断：已达到单轮最大步数上限 ({self.steps}/{self.max_steps})。"
        if self.total_tokens >= self.max_tokens:
            return (
                f"触发 Token 预算熔断：累计消耗 {self.total_tokens:,} tokens，"
                f"超过预算上限 {self.max_tokens:,}。"
            )
        if self.consecutive_errors >= self.max_consecutive_errors:
            return (
                f"触发报错死循环熔断：工具已连续失败 {self.consecutive_errors} 次，"
                "停止自动重试并交回人工介入。"
            )
        return None

    def record_llm_usage(
        self, usage: Any, fallback_prompt_tokens: int, fallback_completion_tokens: int
    ) -> None:
        """优先记录接口返回的真实 usage，网关未返回时降级使用本地估算值。"""
        self.steps += 1
        p_tok = getattr(usage, "prompt_tokens", None) if usage else None
        c_tok = getattr(usage, "completion_tokens", None) if usage else None
        self.prompt_tokens += p_tok if isinstance(p_tok, int) else fallback_prompt_tokens
        self.completion_tokens += (
            c_tok if isinstance(c_tok, int) else fallback_completion_tokens
        )

    def record_tool_outcome(self, all_ok: bool) -> None:
        """任一工具调用失败则递增连续报错计数，只要有一轮全部成功就清零。"""
        self.consecutive_errors = 0 if all_ok else self.consecutive_errors + 1


# ============================================================================
# 5. 手动上下文裁剪（软折叠 + 原子块硬淘汰）
# ============================================================================


def estimate_text_tokens(text: str) -> int:
    """零依赖粗略 Token 估算：中文等非 ASCII 约 1.5 token/字，英文约 0.3 token/字符。"""
    if not text:
        return 0
    est = sum(1.5 if ord(ch) > 127 else 0.3 for ch in text)
    return max(1, int(est))


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    """估算单条消息（含 tool_calls 参数）的 Token 占用。"""
    tokens = 6  # role 与消息边界开销
    content = msg.get("content")
    if isinstance(content, str):
        tokens += estimate_text_tokens(content)
    if msg.get("tool_calls"):
        tokens += estimate_text_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return tokens


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


def _group_atomic_blocks(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """
    将消息列表切分为不可拆分的“原子块”：
    - OpenAI 协议严格要求 `role: "tool"` 必须紧跟对应的 `assistant(tool_calls)`，
      如果粗暴做 messages[-N:] 切片把它们拆散，接口会直接报 400。
    - 因此把 `assistant(tool_calls)` + 其后紧随的全部 `tool` 消息绑成同一个原子块。
    """
    blocks: list[list[dict[str, Any]]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            block = [msg]
            i += 1
            while i < n and messages[i].get("role") == "tool":
                block.append(messages[i])
                i += 1
            blocks.append(block)
        else:
            blocks.append([msg])
            i += 1
    return blocks


def prune_context(
    messages: list[dict[str, Any]],
    system_prompt: str,
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
) -> tuple[list[dict[str, Any]], str | None]:
    """
    两阶段手动上下文裁剪（返回新列表，保留调用方所需结构合法性）：

    阶段 1（软裁剪 - 折叠旧工具输出）：
        不删除历史骨架，只把较早轮次中冗长的 `role: "tool"` 原始输出折叠为简短摘要，
        优先回收最占 Token 的工具日志，尽量减少上下文语义断层。

    阶段 2（硬裁剪 - 按原子块淘汰最早历史）：
        若软裁剪后仍超限，则从最早的原子块开始整块丢弃，直到低于预算；
        注意：从头部裁剪会改变前缀导致 KV Cache 失效，因此只在确实超预算时触发，
        并始终保证保留最后一条 user 提问及最新一轮交互不被破坏。
    """
    system_tokens = estimate_text_tokens(system_prompt) + 8
    budget = max(1000, max_context_tokens - system_tokens)

    # 浅拷贝每条消息，避免意外污染外部引用；同时按原样计算当前体积
    working = [dict(m) for m in messages]
    before_tokens = estimate_messages_tokens(working)
    if before_tokens <= budget:
        return working, None

    notes: list[str] = []

    # ── 阶段 1：软折叠较早的 tool 原始输出（保留最近 2 个原子块完整细节） ──────────
    blocks = _group_atomic_blocks(working)
    protected_tail_blocks = 2
    folded_count = 0
    for block in blocks[:-protected_tail_blocks]:
        for msg in block:
            if msg.get("role") != "tool":
                continue
            raw = msg.get("content") or ""
            if len(raw) <= FOLD_TOOL_OUTPUT_THRESHOLD:
                continue
            preview = raw[:120].replace("\n", " ")
            msg["content"] = json.dumps(
                {
                    "pruned": True,
                    "original_chars": len(raw),
                    "preview": f"{preview}...",
                    "note": "历史工具原始输出已折叠，如需核对细节请重新调用工具。",
                },
                ensure_ascii=False,
            )
            folded_count += 1

    working = [m for b in blocks for m in b]
    if folded_count:
        notes.append(f"折叠 {folded_count} 条旧工具输出")

    # ── 阶段 2：若仍超预算，按原子块从头淘汰，并保证不会以孤儿 tool/assistant 开头 ──
    dropped_blocks = 0
    if estimate_messages_tokens(working) > budget:
        blocks = _group_atomic_blocks(working)
        # 找到最后一个 user 消息所在的块，保证当前任务提问及其后的工具链路尽量保留
        last_user_idx = max(
            (idx for idx, b in enumerate(blocks) if b[0].get("role") == "user"),
            default=0,
        )
        while len(blocks) > 1 and estimate_messages_tokens([m for b in blocks for m in b]) > budget:
            if last_user_idx > 0:
                blocks.pop(0)
                last_user_idx -= 1
                dropped_blocks += 1
            elif len(blocks) > 2:
                # 当前单轮工具步数过多，保留第 0 块（当前 user 提问）和最新 1 块，淘汰中间最旧工具块
                blocks.pop(1)
                dropped_blocks += 1
            else:
                break

        # 防御性校验：裁剪后头部不允许残留孤儿 tool 消息
        while blocks and blocks[0][0].get("role") == "tool":
            blocks.pop(0)
            dropped_blocks += 1

        working = [m for b in blocks for m in b]
        if dropped_blocks:
            notes.append(f"淘汰 {dropped_blocks} 个早期原子块")

    after_tokens = estimate_messages_tokens(working)
    summary = (
        f"上下文裁剪：{before_tokens:,} -> {after_tokens:,} est.tokens（{'，'.join(notes)}）"
        if notes
        else None
    )
    return working, summary


# ============================================================================
# 6. 核心主循环（The Agent Loop）
# ============================================================================


def agent_loop(messages: list[dict[str, Any]], budget: BudgetGuard | None = None) -> BudgetGuard:
    """
    核心 Agent 闭环：
    每一轮依次执行：熔断检查 -> 手动上下文裁剪 -> 调用 LLM -> Schema 校验与执行工具 -> 报错自愈回传。
    """
    guard = budget or BudgetGuard()

    while True:
        # 1) 步数 / Token / 连续报错熔断检查
        halt_reason = guard.check_before_step()
        if halt_reason:
            print(f"\033[31m[熔断] {halt_reason}\033[0m")
            messages.append({"role": "assistant", "content": f"[已停止执行] {halt_reason}"})
            return guard

        # 2) 发送前手动裁剪上下文，确保不超窗口且消息结构合法
        pruned_messages, prune_note = prune_context(messages, SYSTEM_PROMPT, MAX_CONTEXT_TOKENS)
        if prune_note:
            print(f"\033[35m[裁剪] {prune_note}\033[0m")
            messages[:] = pruned_messages

        est_prompt = estimate_messages_tokens(messages) + estimate_text_tokens(SYSTEM_PROMPT)

        # 3) 调用基础模型 API（无任何框架封装）
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, *messages],
                tools=TOOLS,
                max_tokens=4096,
            )
        except APIError as e:
            err_msg = f"模型 API 调用失败：{e}"
            print(f"\033[31m[API异常] {err_msg}\033[0m")
            messages.append({"role": "assistant", "content": f"[API异常] {err_msg}"})
            return guard

        msg = response.choices[0].message
        est_comp = estimate_text_tokens(msg.content or "")
        guard.record_llm_usage(response.usage, est_prompt, est_comp)

        print(
            f"\033[90m[Step {guard.steps}/{guard.max_steps} | "
            f"Tokens {guard.total_tokens:,}/{guard.max_tokens:,} | "
            f"Ctx ~{est_prompt:,} tok]\033[0m"
        )

        # 4) 记录助手回复（包含 tool_calls 时保留完整结构以便下一轮回传）
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        messages.append(assistant_msg)

        # 模型没有发起任何工具调用 -> 任务自然结束，退出循环
        if not msg.tool_calls:
            return guard

        # 5) 逐个校验并执行工具调用；可控异常以结构化 JSON 喂回模型触发自愈
        all_ok = True
        for tc in msg.tool_calls:
            tool_name = tc.function.name
            raw_args = tc.function.arguments
            print(f"\033[33m-> {tool_name}({raw_args[:160]})\033[0m")

            result = execute_tool_call(tool_name, raw_args)
            serialized = json.dumps(result, ensure_ascii=False)

            if result.get("ok"):
                print(f"\033[32m   [ok] {serialized[:180]}\033[0m")
            else:
                all_ok = False
                print(
                    f"\033[31m   [自愈回传:{result.get('error_type')}] "
                    f"{result.get('message', '')[:180]}\033[0m"
                )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": serialized,
                }
            )

        guard.record_tool_outcome(all_ok)


# ============================================================================
# 7. 交互式命令行入口
# ============================================================================

if __name__ == "__main__":
    print(f"HandAgent L2: 极简裸奔 Agent 底座 (model={MODEL})")
    print("输入问题回车发送；输入 /stats 查看上下文统计，/clear 清空历史，q 退出。\n")

    history: list[dict[str, Any]] = []
    session_total_tokens = 0

    while True:
        try:
            query = input("\033[36mloop >> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if query.lower() in ("q", "exit", ""):
            break
        if query == "/clear":
            history.clear()
            print("已清空对话历史。\n")
            continue
        if query == "/stats":
            ctx_tok = estimate_messages_tokens(history)
            print(
                f"历史消息数: {len(history)} | 当前上下文估算: ~{ctx_tok:,} tokens | "
                f"本次会话累计消耗: {session_total_tokens:,} tokens\n"
            )
            continue

        history.append({"role": "user", "content": query})
        run_guard = agent_loop(history)
        session_total_tokens += run_guard.total_tokens

        final_content = history[-1].get("content")
        if final_content:
            print(final_content)
        print()
