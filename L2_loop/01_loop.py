#!/usr/bin/env python3
"""
L2-01: 最基础的 Agent 主循环（The Agent Loop）

本节目标：
    不引任何 Agent 框架，只用原生 OpenAI Chat Completions API，
    用 ~100 行代码跑通 Agent 最核心的最小闭环：

        User -> LLM API -> (有 tool_calls?) -> 执行 bash -> 结果回传 LLM -> ... -> 最终回复

动手实验：
    python 01_loop.py
    尝试输入：查看当前目录下有哪些文件，并统计 agentLoop.py 有多少行
"""

import json
import os
import subprocess
from pathlib import Path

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
    "Use bash to solve tasks. Be concise and act directly."
)

# ── 2. 最简工具定义：仅提供 bash ────────────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "在当前工作目录执行一条 shell 命令。",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }
]


# ── 3. 工具执行 ─────────────────────────────────────────────────────────────
def run_bash(command: str) -> str:
    """最简命令执行：只做最基础的高危词拦截与超时保护。"""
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
            timeout=30,
        )
        out = (r.stdout + r.stderr).strip()
        return out[:8000] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (30s)"
    except OSError as e:
        return f"Error: {e}"


# ── 4. 核心主循环（Agent Loop） ──────────────────────────────────────────────
def agent_loop(messages: list[dict]) -> None:
    """只要模型还想调工具，就持续把工具结果喂回给模型，直到模型直接回复文本。"""
    while True:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, *messages],
            tools=TOOLS,
            max_tokens=4096,
        )
        msg = response.choices[0].message

        # 把本轮 assistant 消息（含 tool_calls）追加进历史
        assistant_msg: dict = {"role": "assistant", "content": msg.content}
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

        # 没有工具调用，说明模型已给出最终答案，退出循环
        if not msg.tool_calls:
            return

        # 执行所有工具调用，并将结果以 role="tool" 逐条回传
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            command = args["command"]
            print(f"\033[33m$ {command}\033[0m")
            output = run_bash(command)
            print(output[:200])
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": output,
                }
            )


# ── 5. 交互入口 ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"L2-01: 最基础 Agent Loop (model={MODEL})")
    print("输入问题回车发送，输入 q 退出。\n")

    history: list[dict] = []
    while True:
        try:
            query = input("\033[36m01 >> \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in ("q", "exit", ""):
            break

        history.append({"role": "user", "content": query})
        agent_loop(history)
        if history[-1].get("content"):
            print(history[-1]["content"])
        print()
