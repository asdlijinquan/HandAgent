#!/usr/bin/env python3
"""
L2-03: 报错自愈（结构化可控异常回传）

相对 02_schema.py 的新增内容（标记 [+ 新增]）：
    1. 统一结构化响应信封 make_tool_ok() / make_tool_error()：
       所有工具结果统一以 JSON 返回，失败时不再丢裸字符串或让异常崩溃，
       而是明确返回 error_type / message / recoverable / hint / details。
    2. 区分“可控异常”与“不可控异常”：
       - 可控异常（参数错、文件不存在、命令返回非零 exit_code、超时、高危拦截、工具内部异常）：
         结构化喂回模型，让模型读取 hint 后自主修正参数或换策略重试。
       - 不可控异常（模型 API 认证/网络中断等）：在主循环外层捕获并优雅提示。
    3. 超长输出头尾截断 _truncate_text()：避免单次报错日志把上下文撑爆。

动手实验：
    python 03_self_healing.py
    尝试输入：请读取当前目录下不存在的 foo.py 的前 3 行，如果文件不存在请自行排查并读取正确的 01_loop.py 前 3 行
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import APIError, OpenAI

# ── 1. 模型客户端配置 ───────────────────────────────────────────────────────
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
# [+ 修改] 在 System Prompt 中明确告知模型：收到 ok=false 时读取 hint 自主修正
SYSTEM_PROMPT = (
    f"You are a coding agent working in {WORKDIR}. "
    "Use the provided tools to inspect files, edit code, and run commands. "
    "When a tool returns ok=false, read error_type/message/hint carefully and fix your next call. "
    "Be concise and act directly."
)
MAX_TOOL_OUTPUT_CHARS = 8000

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


# ── 3. [+ 新增] 结构化返回信封（报错自愈的核心协议） ─────────────────────────
def make_tool_ok(data: Any) -> dict[str, Any]:
    """成功返回统一信封。"""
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
    [+ 新增] 可控异常统一信封。
    用 error_type（错因分类）+ hint（修正建议）代替裸报错，大幅提升模型自愈成功率。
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
    """参数校验失败时返回结构化 make_tool_error，直接喂回给模型修正。"""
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
            "请确保 arguments 是严格合法的 JSON 对象字符串，注意引号与反斜杠转义。",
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


# ── 4. 工具实现（将可控异常转化为结构化自愈反馈） ────────────────────────────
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
    """[+ 新增] 超长输出保留头尾，防止单次输出撑爆窗口。"""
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
            "请缩小范围、加非交互参数或适当调大 timeout（最大 120s）后重试。",
            details={"partial_stdout": _truncate_text(str(e.stdout or ""), 1000)},
        )
    except OSError as e:
        return make_tool_error(
            "os_error",
            f"命令启动失败：{e}",
            "请检查命令语法或当前操作系统是否支持该命令。",
        )

    stdout = _truncate_text(r.stdout.strip())
    stderr = _truncate_text(r.stderr.strip())
    if r.returncode != 0:
        # [+ 新增] 非零退出码不直接丢给用户，而是连同 stderr 喂回模型让其自愈
        return make_tool_error(
            "command_failed",
            f"命令执行失败，退出码 {r.returncode}。",
            "请根据 stderr/stdout 定位错误原因（如路径、语法或系统命令差异），修正后重试。",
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
        return make_tool_error(
            "file_not_found",
            f"文件不存在：{target}",
            "请先用 bash 列出目录确认正确的文件路径。",
        )
    if target.is_dir():
        return make_tool_error(
            "is_directory",
            f"目标路径是目录而非文件：{target}",
            "请用 bash 列出目录，或传入具体文件路径。",
        )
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
            "不要修改 .env 文件，请改写其他目标文件。",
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
    """[+ 修改] 校验 + 执行 + 兜底捕获异常，保证任何工具错误都变成结构化 JSON。"""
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


# ── 5. 核心主循环（Agent Loop） ──────────────────────────────────────────────
def agent_loop(messages: list[dict[str, Any]]) -> None:
    while True:
        # [+ 新增] 捕获不可控的 API 层异常，避免整个命令行崩溃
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
            return

        msg = response.choices[0].message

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
            return

        for tc in msg.tool_calls:
            print(f"\033[33m-> {tc.function.name}({tc.function.arguments[:140]})\033[0m")
            result = execute_tool_call(tc.function.name, tc.function.arguments)
            serialized = json.dumps(result, ensure_ascii=False)

            # [+ 新增] 直观区分正常结果与“自愈回传”日志
            if result.get("ok"):
                print(f"\033[32m   [ok] {serialized[:180]}\033[0m")
            else:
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


# ── 6. 交互入口 ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"L2-03: 报错自愈 Self-Healing (model={MODEL})")
    print("输入问题回车发送，输入 q 退出。\n")

    history: list[dict[str, Any]] = []
    while True:
        try:
            query = input("\033[36m03 >> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in ("q", "exit", ""):
            break

        history.append({"role": "user", "content": query})
        agent_loop(history)
        if history[-1].get("content"):
            print(history[-1]["content"])
        print()
