#!/usr/bin/env python3
"""
L2-05: 手动上下文裁剪（完整最小闭环底座）

相对 04_budget_guard.py 的新增内容（标记 [+ 新增]）：
    1. 两阶段手动上下文裁剪 prune_context()：
       - 阶段 1（软裁剪）：折叠较早轮次冗长的 role="tool" 原始输出为短预览，
         保留最近 2 个原子块完整细节，优先回收最占 Token 的工具日志。
       - 阶段 2（硬裁剪）：若仍超预算，按“原子块”（把 assistant(tool_calls) 与其后紧跟的
         全部 tool 结果绑成不可拆分的整体）从头淘汰，彻底避免切出孤儿 tool 消息导致 400 报错；
         同时在注释中标明头部裁剪会改变前缀导致 KV Cache 失效，因此只在真正超限时触发。
    2. 在主循环发请求前接入 prune_context()，并在观测日志中显示当前上下文估算 Token。
    3. 交互入口增加 /stats（查看历史消息数与上下文 Token 估算）与 /clear（清空历史）。

至此，5 个最小核心模块全部集齐：
    01 主循环 -> 02 Schema参数校验 -> 03 报错自愈 -> 04 步数/Token熔断 -> 05 手动上下文裁剪

动手实验：
    # 故意把上下文上限调小到 1500，连续多问几轮看触发软折叠与原子块硬淘汰：
    $env:AGENT_MAX_CTX_TOKENS="1500"; python 05_context_pruning.py
"""

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import APIError, OpenAI

# ── 1. 模型客户端与运行护栏配置 ──────────────────────────────────────────────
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

MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "12"))
MAX_TOKEN_BUDGET = int(os.getenv("AGENT_MAX_TOKENS", "60000"))
MAX_CONSECUTIVE_ERRORS = int(os.getenv("AGENT_MAX_ERRORS", "4"))

# [+ 新增] 上下文窗口裁剪阈值
MAX_CONTEXT_TOKENS = int(os.getenv("AGENT_MAX_CTX_TOKENS", "12000"))
FOLD_TOOL_OUTPUT_THRESHOLD = 300  # 旧工具输出超过该字符数优先折叠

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


# ── 5. 步数 / Token / 报错死循环熔断器 ───────────────────────────────────────
def estimate_text_tokens(text: str) -> int:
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
        self.steps += 1
        p_tok = getattr(usage, "prompt_tokens", None) if usage else None
        c_tok = getattr(usage, "completion_tokens", None) if usage else None
        self.prompt_tokens += p_tok if isinstance(p_tok, int) else fallback_prompt
        self.completion_tokens += c_tok if isinstance(c_tok, int) else fallback_completion

    def record_tool_outcome(self, all_ok: bool) -> None:
        self.consecutive_errors = 0 if all_ok else self.consecutive_errors + 1


# ── 6. [+ 新增] 手动上下文裁剪（软折叠 + 原子块硬淘汰） ───────────────────────
def _group_atomic_blocks(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """
    [+ 新增] 把消息列表切分为不可拆分的“原子块”：
    OpenAI 协议严格要求 role="tool" 前面必须紧跟对应的 assistant(tool_calls)，
    若直接做 messages[-10:] 切片切在中间会直接报 400。
    因此把 `assistant(tool_calls)` + 后续连续的 `tool` 消息绑成一个原子块。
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
    [+ 新增] 两阶段手动上下文裁剪：
    - 阶段 1（软折叠）：只折叠早期冗长的 tool 原始输出，保留对话骨架与最近 2 个原子块完整细节。
    - 阶段 2（硬淘汰）：仍超预算时按原子块从头丢弃；注意头部裁剪会破坏前缀导致 KV Cache 失效，
      因此只在真正超限时触发，且始终保护当前最新 user 提问与最后一步交互。
    """
    budget = max(1000, max_context_tokens - estimate_text_tokens(system_prompt) - 8)
    working = [dict(m) for m in messages]
    before_tokens = estimate_messages_tokens(working)
    if before_tokens <= budget:
        return working, None

    notes: list[str] = []

    # 阶段 1：软折叠较早的 tool 输出（跳过末尾 2 个原子块）
    blocks = _group_atomic_blocks(working)
    folded = 0
    for block in blocks[:-2]:
        for msg in block:
            if msg.get("role") != "tool":
                continue
            raw = msg.get("content") or ""
            if len(raw) <= FOLD_TOOL_OUTPUT_THRESHOLD:
                continue
            msg["content"] = json.dumps(
                {
                    "pruned": True,
                    "original_chars": len(raw),
                    "preview": raw[:120].replace("\n", " ") + "...",
                    "note": "历史工具原始输出已折叠，如需核对细节请重新调用工具。",
                },
                ensure_ascii=False,
            )
            folded += 1

    working = [m for b in blocks for m in b]
    if folded:
        notes.append(f"折叠 {folded} 条旧工具输出")

    # 阶段 2：若软折叠后仍超限，按原子块从头淘汰
    dropped = 0
    if estimate_messages_tokens(working) > budget:
        blocks = _group_atomic_blocks(working)
        last_user_idx = max(
            (idx for idx, b in enumerate(blocks) if b[0].get("role") == "user"),
            default=0,
        )
        while len(blocks) > 1 and estimate_messages_tokens([m for b in blocks for m in b]) > budget:
            if last_user_idx > 0:
                blocks.pop(0)
                last_user_idx -= 1
                dropped += 1
            elif len(blocks) > 2:
                # 单轮工具步数过多：保留当前 user 提问（下标 0）与最新工具块，淘汰中间最旧工具块
                blocks.pop(1)
                dropped += 1
            else:
                break

        # 防御性校验：裁剪结果头部绝不允许残留孤儿 tool 消息
        while blocks and blocks[0][0].get("role") == "tool":
            blocks.pop(0)
            dropped += 1

        working = [m for b in blocks for m in b]
        if dropped:
            notes.append(f"淘汰 {dropped} 个早期原子块")

    after_tokens = estimate_messages_tokens(working)
    summary = (
        f"上下文裁剪：{before_tokens:,} -> {after_tokens:,} est.tokens（{'，'.join(notes)}）"
        if notes
        else None
    )
    return working, summary


# ── 7. 核心主循环（挂载 5 大完整模块） ───────────────────────────────────────
def agent_loop(
    messages: list[dict[str, Any]], budget: BudgetGuard | None = None
) -> BudgetGuard:
    guard = budget or BudgetGuard()

    while True:
        halt_reason = guard.check_before_step()
        if halt_reason:
            print(f"\033[31m[熔断] {halt_reason}\033[0m")
            messages.append({"role": "assistant", "content": f"[已停止执行] {halt_reason}"})
            return guard

        # [+ 新增] 发送给模型前执行手动上下文裁剪
        pruned, prune_note = prune_context(messages, SYSTEM_PROMPT, MAX_CONTEXT_TOKENS)
        if prune_note:
            print(f"\033[35m[裁剪] {prune_note}\033[0m")
            messages[:] = pruned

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
        guard.record_llm_usage(
            response.usage, est_prompt, estimate_text_tokens(msg.content or "")
        )
        print(
            f"\033[90m[Step {guard.steps}/{guard.max_steps} | "
            f"Tokens {guard.total_tokens:,}/{guard.max_tokens:,} | "
            f"Ctx ~{est_prompt:,} tok]\033[0m"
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

        guard.record_tool_outcome(all_ok)


# ── 8. 交互入口 ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(
        f"L2-05: 完整极简底座 (model={MODEL}, max_steps={MAX_STEPS}, "
        f"max_ctx={MAX_CONTEXT_TOKENS:,} tok)"
    )
    print("输入问题回车发送；输入 /stats 查看上下文统计，/clear 清空历史，q 退出。\n")

    history: list[dict[str, Any]] = []
    session_tokens = 0
    while True:
        try:
            query = input("\033[36m05 >> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in ("q", "exit", ""):
            break
        # [+ 新增] 便于观察上下文增长与手动重置的调试命令
        if query == "/clear":
            history.clear()
            print("已清空对话历史。\n")
            continue
        if query == "/stats":
            print(
                f"历史消息数: {len(history)} | 当前上下文估算: ~{estimate_messages_tokens(history):,} tok | "
                f"本次会话累计消耗: {session_tokens:,} tok\n"
            )
            continue

        history.append({"role": "user", "content": query})
        run_guard = agent_loop(history)
        session_tokens += run_guard.total_tokens
        if history[-1].get("content"):
            print(history[-1]["content"])
        print()
