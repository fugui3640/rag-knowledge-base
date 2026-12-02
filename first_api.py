import os
from openai import OpenAI

api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise RuntimeError("没有读取到 API Key，请检查环境变量")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

# 先让用户输入问题
question = input("你想问 AI 什么？")

# 调用大模型 API
response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {
            "role": "system",
            "content": "你是一名 AI 应用开发导师，回答要简洁、具体，优先给出可以动手实践的步骤。"
        },
        {
            "role": "user",
            "content": question
        }
    ],
    max_tokens=200
)

# 打印模型回答
print(response.choices[0].message.content)