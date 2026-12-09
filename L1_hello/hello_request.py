import os
import requests
from dotenv import load_dotenv

# 自动读取同目录下的 .env 文件
load_dotenv()

api_key = os.getenv("AGNES_API_KEY")
if not api_key:
    raise ValueError("未检测到 AGNES_API_KEY，请检查 .env 文件或环境变量配置")

url = "https://api.agnes-ai.cn/v1/chat/completions"
headers = {
    "Authorization": api_key,
    "Content-Type": "application/json",
}
payload = {
    "model": "agnes-3.0-flash",
    "messages": [{"role": "user", "content": "你好！"}],
}

response = requests.post(url, headers=headers, json=payload, timeout=30)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])