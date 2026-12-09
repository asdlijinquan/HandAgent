#!/usr/bin/env python3
"""
L2-02: Tool Schema 定义与原生参数校验

相对 01_loop.py 的新增内容（标记 [+ 新增]）：
    1. 扩展工具集：提供 bash、read_file、write_file 三个结构化工具 Schema，
       显式声明 required、additionalProperties: False、类型与数值/长度范围。
    2. 新增原生参数校验器 validate_tool_call()：
       - 拦截模型幻觉出的未知工具名
       - 拦截非法/截断 JSON 参数
       - 拦截缺少必填项、拼错多余字段、类型不匹配（排除 bool 伪装 int）与越界值
    3. 统一工具分发入口 execute_tool_call()：先校验、再执行，杜绝 KeyError/TypeError 崩掉主循环。

动手实验：
    python 02_schema.py
    尝试输入：用 read_file 读取 01_loop.py 的第 1 到 15 行，总结它的主循环逻辑
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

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
SYSTEM_PROMPT = (
    f"You are a coding agent working in {WORKDIR}. "
    "Use the provided tools to inspect files, edit code, and run commands. "
    "Be concise and act directly."
)

# ── 2. [+ 新增] 严格的 Tool Schema 定义与原生校验器 ──────────────────────────
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "在当前工作目录执行一条 shell 命令。",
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

# 工具名 -> 参数 Schema 的映射，供运行时校验查表
TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    t["function"]["name"]: t["function"]["parameters"] for t in TOOLS
}


def _check_json_type(value: Any, expected: str) -> bool:
    """原生 JSON Schema 类型检查（Python 中 bool 是 int 子类，需单独排除）。"""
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
) -> tuple[dict[str, Any] | None, str | None]:
    """
    [+ 新增] 严格按 TOOLS Schema 校验模型输出的工具调用。
    返回 (validated_args, error_message)；校验通过时 error_message 为 None。
    """
    # 1) 工具名存在性检查
    if tool_name not in TOOL_SCHEMAS:
        return None, f"Error: 未知工具 '{tool_name}'，可用工具：{list(TOOL_SCHEMAS.keys())}"

    # 2) JSON 解析检查
    try:
        args = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as e:
        return None, f"Error: 参数不是合法 JSON：{e}"

    if not isinstance(args, dict):
        return None, f"Error: 参数顶层必须是 JSON object，实际收到 {type(args).__name__}"

    schema = TOOL_SCHEMAS[tool_name]
    props: dict[str, dict[str, Any]] = schema.get("properties", {})
    required: list[str] = schema.get("required", [])
    errors: list[str] = []

    # 3) 必填字段检查
    for req_key in required:
        if req_key not in args or args[req_key] is None:
            errors.append(f"缺少必填参数 '{req_key}'")

    # 4) 多余字段检查（防止参数拼错被静默忽略）
    if schema.get("additionalProperties") is False:
        unknown = [k for k in args if k not in props]
        if unknown:
            errors.append(f"存在未定义参数 {unknown}，仅允许 {list(props.keys())}")

    # 5) 类型与边界检查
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
        return None, "Error: 参数校验失败 - " + "；".join(errors)

    return args, None


# ── 3. 工具实现与统一分发 ───────────────────────────────────────────────────
def run_bash(command: str, timeout: int = 30) -> str:
    dangerous = ("rm -rf /", "sudo ", "shutdown", "reboot", "> /dev/")
    if any(d in command.lower() for d in dangerous):
        return "Error: Dangerous command blocked"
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
        out = (r.stdout + r.stderr).strip()
        return out[:8000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return f"Error: Timeout ({timeout}s)"
    except OSError as e:
        return f"Error: {e}"


def run_read_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
    if end_line is not None and end_line < start_line:
        return f"Error: end_line ({end_line}) 不能小于 start_line ({start_line})"
    target = Path(path) if Path(path).is_absolute() else WORKDIR / path
    if not target.exists():
        return f"Error: 文件不存在：{target}"
    if target.is_dir():
        return f"Error: 目标是目录而非文件：{target}"
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    slice_end = len(lines) if end_line is None else min(end_line, len(lines))
    numbered = "\n".join(
        f"{start_line + i}: {line}" for i, line in enumerate(lines[start_line - 1 : slice_end])
    )
    return numbered[:8000] if numbered else "(empty)"


def run_write_file(path: str, content: str) -> str:
    target = (Path(path) if Path(path).is_absolute() else WORKDIR / path).resolve()
    if target.name == ".env" or target.name.startswith(".env."):
        return f"Error: 禁止修改敏感文件 {target.name}"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"OK: 已写入 {target} ({len(content.encode('utf-8'))} bytes)"


TOOL_HANDLERS = {
    "bash": run_bash,
    "read_file": run_read_file,
    "write_file": run_write_file,
}


def execute_tool_call(tool_name: str, raw_arguments: str) -> str:
    """[+ 新增] 先走 Schema 参数校验，通过后再分发执行。"""
    args, err = validate_tool_call(tool_name, raw_arguments)
    if err is not None:
        return err
    assert args is not None
    return TOOL_HANDLERS[tool_name](**args)


# ── 4. 核心主循环（Agent Loop） ──────────────────────────────────────────────
def agent_loop(messages: list[dict[str, Any]]) -> None:
    while True:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, *messages],
            tools=TOOLS,
            max_tokens=4096,
        )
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

        # [+ 修改] 不再直接 json.loads + 硬编码 bash，改由统一入口校验并分发
        for tc in msg.tool_calls:
            print(f"\033[33m-> {tc.function.name}({tc.function.arguments[:140]})\033[0m")
            output = execute_tool_call(tc.function.name, tc.function.arguments)
            print(f"   {output[:200]}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": output,
                }
            )


# ── 5. 交互入口 ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"L2-02: Tool Schema 与参数校验 (model={MODEL})")
    print("输入问题回车发送，输入 q 退出。\n")

    history: list[dict[str, Any]] = []
    while True:
        try:
            query = input("\033[36m02 >> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in ("q", "exit", ""):
            break

        history.append({"role": "user", "content": query})
        agent_loop(history)
        if history[-1].get("content"):
            print(history[-1]["content"])
        print()
