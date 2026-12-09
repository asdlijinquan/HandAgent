#!/usr/bin/env python3
"""
L2-04: 步数、Token 预算与报错死循环熔断器（BudgetGuard）

相对 03_self_healing.py 的新增内容（标记 [+ 新增]）：
    1. 引入 BudgetGuard 熔断器，解决裸循环的三大失控风险：
       - 步数上限（max_steps）              : 防止模型无限探索/反复调工具不收尾
       - Token 预算上限（max_tokens）       : 防止长上下文 + 多步循环导致费用失控
       - 连续报错上限（max_consecutive_errors）: 当自愈连续失败陷入死循环时及时捞出来
    2. 真实 usage 优先 + 本地估算兜底：优先统计 API 返回的 usage，未返回时降级用本地估算。
    3. 每步打印实时观测条：[Step X/12 | Tokens ...]，直观感受每一步的消耗变化。

动手实验：
    # 故意把步数上限设为 1，观察多步任务触发步数熔断：
    $env:AGENT_MAX_STEPS="1"; python 04_budget_guard.py
"""

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import APIError, OpenAI

# ── 1. 模型客户端与预算护栏配置 ──────────────────────────────────────────────
load_dotenv(override=True)

API_KEY = os.getenv("AGNES_API_KEY")
if not API_KEY:
    raise ValueError("未读取到 AGNES_API_KEY，请检查 .env 文件路径和变量名")

client = OpenAI(
    api_key=API_KEY,
    base_url=os.getenv("AGNES_BASE_URL", "https://api.agnes-ai.cn/v1"),
)
MODEL = os.getenv("MODEL_ID", "agnes-3.0-flash")
WORKDIR = Path.cwd().resolve()
SYSTEM_PROMPT = (
    f"You are a coding agent working in {WORKDIR}. "
    "Use the provided tools to inspect files, edit code, and run commands. "
    "When a tool returns ok=false, read error_type/message/hint carefully and fix your next call. "
    "Be concise and act directly."
)
MAX_TOOL_OUTPUT_CHARS = 8000

# [+ 新增] 熔断阈值（支持环境变量覆盖，方便做压测实验）
MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "12"))
MAX_TOKEN_BUDGET = int(os.getenv("AGENT_MAX_TOKENS", "60000"))
MAX_CONSECUTIVE_ERRORS = int(os.getenv("AGENT_MAX_ERRORS", "4"))

# ── 2. Tool Schema 定义与参数校验 ───────────────────────────────────────────
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "在当前工作目录执行一条 shell 命令并返回退出码、stdout 与 stderr。",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "minLength": 1, "description": "非空 shell 命令。"},
                    "timeout": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 120,
                        "description": "超时秒数（1~120，默认 30）。",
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
            "description": "按行号范围读取文本文件内容。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1, "description": "文件路径。"},
                    "start_line": {"type": "integer", "minimum": 1, "description": "起始行号（默认 1）。"},
                    "end_line": {"type": "integer", "minimum": 1, "description": "结束行号（包含）。"},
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
            "description": "向指定路径写入文本内容（父目录不存在会自动创建）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "minLength": 1, "description": "目标文件路径。"},
                    "content": {"type": "string", "description": "写入的完整文本。"},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    t["function"]["name"]: t["function"]["parameters"] for t in TOOLS
}


# ── 3. 结构化返回信封与 Schema 校验 ─────────────────────────────────────────
def make_tool_ok(data: Any) -> dict[str, Any]:
    return {"ok": True, "data": data}


def make_tool_error(
    error_type: str,
    message: str,
    hint: str,
    *,
    recoverable: bool = True,
    details: Any = None,
) -> dict[str, Any]:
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
    if tool_name not in TOOL_SCHEMAS:
        return None, make_tool_error(
            "tool_not_found",
            f"未知工具 '{tool_name}'。",
            f"请仅从可用工具中选择：{', '.join(TOOL_SCHEMAS.keys())}",
        )
    try:
        args = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as e:
        return None, make_tool_error(
            "invalid_json",
            f"参数不是合法 JSON：{e}",
            "请确保 arguments 是严格合法的 JSON 对象字符串。",
        )
    if not isinstance(args, dict):
        return None, make_tool_error(
            "validation_error",
            f"参数顶层必须是 JSON object，实际收到 {type(args).__name__}。",
            "请以 JSON 对象格式传递命名参数。",
        )

    schema = TOOL_SCHEMAS[tool_name]
    props = schema.get("properties", {})
    required = schema.get("required", [])
    errors: list[str] = []

    for req_key in required:
        if req_key not in args or args[req_key] is None:
            errors.append(f"缺少必填参数 '{req_key}'")
    if schema.get("additionalProperties") is False:
        unknown = [k for k in args if k not in props]
        if unknown:
            errors.append(f"存在未定义参数 {unknown}，仅允许 {list(props.keys())}")
    for key, val in args.items():
        if key not in props:
            continue
        rule = props[key]
        expected_type = rule.get("type")
        if expected_type and not _check_json_type(val, expected_type):
            errors.append(f"参数 '{key}' 应为 {expected_type}，实际为 {type(val).__name__}")
            continue
        if isinstance(val, str) and "minLength" in rule and len(val.strip()) < rule["minLength"]:
            errors.append(f"参数 '{key}' 不能为空")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            if "minimum" in rule and val < rule["minimum"]:
                errors.append(f"参数 '{key}' 不能小于 {rule['minimum']}（当前 {val}）")
            if "maximum" in rule and val > rule["maximum"]:
                errors.append(f"参数 '{key}' 不能大于 {rule['maximum']}（当前 {val}）")

    if errors:
        return None, make_tool_error(
            "validation_error",
            "参数校验失败：" + "；".join(errors),
            f"请严格对照工具 '{tool_name}' 的 Schema 修正参数后重试。",
            details={"expected_properties": list(props.keys()), "required": required},
        )
    return args, None


# ── 4. 工具实现 ─────────────────────────────────────────────────────────────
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
    if len(text) <= limit:
        return text
    head = int(limit * 0.7)
    tail = limit - head
    return f"{text[:head]}\n\n... [中间已省略 {len(text) - limit} 字符] ...\n\n{text[-tail:]}"


def run_bash(command: str, timeout: int = 30) -> dict[str, Any]:
    if any(p in command.lower() for p in DANGEROUS_PATTERNS):
        return make_tool_error(
            "dangerous_command_blocked",
            f"高危命令已被安全护栏拦截：{command}",
            "请改用安全、作用范围明确的命令。",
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
            "请缩小范围或调大 timeout（最大 120s）后重试。",
            details={"partial_stdout": _truncate_text(str(e.stdout or ""), 1000)},
        )
    except OSError as e:
        return make_tool_error("os_error", f"命令启动失败：{e}", "请检查命令语法或系统支持。")

    stdout = _truncate_text(r.stdout.strip())
    stderr = _truncate_text(r.stderr.strip())
    if r.returncode != 0:
        return make_tool_error(
            "command_failed",
            f"命令执行失败，退出码 {r.returncode}。",
            "请根据 stderr/stdout 定位原因并修正重试。",
            details={"exit_code": r.returncode, "stdout": stdout, "stderr": stderr},
        )
    return make_tool_ok({"exit_code": 0, "stdout": stdout or "(no output)", "stderr": stderr})


def run_read_file(
    path: str, start_line: int = 1, end_line: int | None = None
) -> dict[str, Any]:
    if end_line is not None and end_line < start_line:
        return make_tool_error(
            "validation_error",
            f"end_line ({end_line}) 不能小于 start_line ({start_line})。",
            "请保证 end_line >= start_line 后重试。",
        )
    target = Path(path) if Path(path).is_absolute() else WORKDIR / path
    if not target.exists():
        return make_tool_error("file_not_found", f"文件不存在：{target}", "请先用 bash 确认路径。")
    if target.is_dir():
        return make_tool_error("is_directory", f"目标是目录而非文件：{target}", "请传入具体文件路径。")
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        return make_tool_error("io_error", f"读取失败：{e}", "请检查文件权限或路径。")

    slice_end = len(lines) if end_line is None else min(end_line, len(lines))
    numbered = "\n".join(
        f"{start_line + i}: {line}" for i, line in enumerate(lines[start_line - 1 : slice_end])
    )
    return make_tool_ok(
        {
            "path": str(target),
            "total_lines": len(lines),
            "shown_range": [start_line, slice_end],
            "content": _truncate_text(numbered),
        }
    )


def run_write_file(path: str, content: str) -> dict[str, Any]:
    target = (Path(path) if Path(path).is_absolute() else WORKDIR / path).resolve()
    if target.name == ".env" or target.name.startswith(".env."):
        return make_tool_error(
            "permission_denied",
            f"安全护栏禁止修改敏感文件：{target.name}",
            "不要修改 .env 文件。",
        )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except OSError as e:
        return make_tool_error("io_error", f"写入失败：{e}", "请检查路径合法性与写权限。")
    return make_tool_ok({"path": str(target), "bytes_written": len(content.encode("utf-8"))})


TOOL_HANDLERS = {
    "bash": run_bash,
    "read_file": run_read_file,
    "write_file": run_write_file,
}


def execute_tool_call(tool_name: str, raw_arguments: str) -> dict[str, Any]:
    args, err = validate_tool_call(tool_name, raw_arguments)
    if err is not None:
        return err
    assert args is not None
    try:
        return TOOL_HANDLERS[tool_name](**args)
    except Exception as e:
        return make_tool_error(
            "unexpected_tool_exception",
            f"工具 '{tool_name}' 内部异常：{type(e).__name__}: {e}",
            "请检查参数或换一种方式完成任务。",
        )


# ── 5. [+ 新增] 步数 / Token / 报错死循环熔断器 ──────────────────────────────
def estimate_text_tokens(text: str) -> int:
    """零依赖粗略估算：中文等非 ASCII 约 1.5 token/字，英文约 0.3 token/字符。"""
    if not text:
        return 0
    return max(1, int(sum(1.5 if ord(ch) > 127 else 0.3 for ch in text)))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += 6
        if isinstance(msg.get("content"), str):
            total += estimate_text_tokens(msg["content"])
        if msg.get("tool_calls"):
            total += estimate_text_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return total


@dataclass
class BudgetGuard:
    """[+ 新增] 单次任务的预算与安全熔断器。"""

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
        """发起 LLM 请求前检查三重护栏；触发熔断时返回明确原因。"""
        if self.steps >= self.max_steps:
            return f"触发步数熔断：已达到单轮最大步数上限 ({self.steps}/{self.max_steps})。"
        if self.total_tokens >= self.max_tokens:
            return (
                f"触发 Token 预算熔断：累计消耗 {self.total_tokens:,} tokens，"
                f"超过上限 {self.max_tokens:,}。"
            )
        if self.consecutive_errors >= self.max_consecutive_errors:
            return (
                f"触发报错死循环熔断：工具连续失败 {self.consecutive_errors} 次，"
                "停止自动重试并交回人工处理。"
            )
        return None

    def record_llm_usage(
        self, usage: Any, fallback_prompt: int, fallback_completion: int
    ) -> None:
        """优先记录接口真实 usage，网关未提供时降级为本地估算。"""
        self.steps += 1
        p_tok = getattr(usage, "prompt_tokens", None) if usage else None
        c_tok = getattr(usage, "completion_tokens", None) if usage else None
        self.prompt_tokens += p_tok if isinstance(p_tok, int) else fallback_prompt
        self.completion_tokens += c_tok if isinstance(c_tok, int) else fallback_completion

    def record_tool_outcome(self, all_ok: bool) -> None:
        """本步所有工具成功则清零连续报错计数，否则 +1。"""
        self.consecutive_errors = 0 if all_ok else self.consecutive_errors + 1


# ── 6. 核心主循环（挂载 BudgetGuard） ────────────────────────────────────────
def agent_loop(
    messages: list[dict[str, Any]], budget: BudgetGuard | None = None
) -> BudgetGuard:
    guard = budget or BudgetGuard()

    while True:
        # [+ 新增] 1) 每一步发起模型调用前先过熔断检查
        halt_reason = guard.check_before_step()
        if halt_reason:
            print(f"\033[31m[熔断] {halt_reason}\033[0m")
            messages.append({"role": "assistant", "content": f"[已停止执行] {halt_reason}"})
            return guard

        est_prompt = estimate_messages_tokens(messages) + estimate_text_tokens(SYSTEM_PROMPT)

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, *messages],
                tools=TOOLS,
                max_tokens=4096,
            )
        except APIError as e:
            err_msg = f"[API异常] 模型调用失败：{e}"
            print(f"\033[31m{err_msg}\033[0m")
            messages.append({"role": "assistant", "content": err_msg})
            return guard

        msg = response.choices[0].message
        # [+ 新增] 2) 统计步数与 Token 消耗，打印实时观测信息
        guard.record_llm_usage(
            response.usage, est_prompt, estimate_text_tokens(msg.content or "")
        )
        print(
            f"\033[90m[Step {guard.steps}/{guard.max_steps} | "
            f"Tokens {guard.total_tokens:,}/{guard.max_tokens:,}]\033[0m"
        )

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

        if not msg.tool_calls:
            return guard

        all_ok = True
        for tc in msg.tool_calls:
            print(f"\033[33m-> {tc.function.name}({tc.function.arguments[:140]})\033[0m")
            result = execute_tool_call(tc.function.name, tc.function.arguments)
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

        # [+ 新增] 3) 更新连续报错计数，供下一轮判断是否陷入死循环
        guard.record_tool_outcome(all_ok)


# ── 7. 交互入口 ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(
        f"L2-04: 步数与 Token 预算熔断 (model={MODEL}, "
        f"max_steps={MAX_STEPS}, max_tokens={MAX_TOKEN_BUDGET:,})"
    )
    print("输入问题回车发送，输入 q 退出。\n")

    history: list[dict[str, Any]] = []
    session_tokens = 0
    while True:
        try:
            query = input("\033[36m04 >> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in ("q", "exit", ""):
            break

        history.append({"role": "user", "content": query})
        run_guard = agent_loop(history)
        session_tokens += run_guard.total_tokens
        if history[-1].get("content"):
            print(history[-1]["content"])
        print(f"\033[90m(本次会话累计消耗: {session_tokens:,} tokens)\033[0m\n")
