import os
from openai import OpenAI
from dotenv import load_dotenv

# 自动读取同目录下的 .env 文件
load_dotenv()

api_key = os.getenv("AGNES_API_KEY")
if not api_key:
    raise ValueError("未读取到 AGNES_API_KEY，请检查 .env 文件路径和变量名")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.agnes-ai.cn/v1",
)

completion = client.chat.completions.create(
    model="agnes-3.0-flash",
    messages=[{"role": "user", "content": "你好！"}],
)
print(completion.choices[0].message.content)