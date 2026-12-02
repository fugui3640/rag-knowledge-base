# -*- coding: utf-8 -*-
"""命令行版 AI 助手：用 Python 调 DeepSeek API。

用法：
    python cli_demo.py "RAG 是什么？"
    python cli_demo.py            # 进入对话模式

密钥从 .env 或环境变量 DEEPSEEK_API_KEY 读取，代码中不写死。
"""
import os
import sys

import requests
from dotenv import load_dotenv

# 让脚本能从任意目录运行：优先读脚本同目录的 .env，再读环境变量
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

API_URL = "https://api.deepseek.com/chat/completions"


def ask(question: str) -> str:
    """调用 DeepSeek，返回回答文本。"""
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        return "未配置 DEEPSEEK_API_KEY，请把 .env.example 复制为 .env 并填入密钥。"

    resp = requests.post(
        API_URL,
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
        },
        json={
            "model": "deepseek-chat",
            "messages": [
                {"role": "system", "content": "你是一名 AI 应用开发导师，回答简洁、具体。"},
                {"role": "user", "content": question},
            ],
            "temperature": 0.3,   # 报告/讲解类任务：稳定为主
            "max_tokens": 400,
        },
        timeout=30,               # 必须设超时，否则可能一直等
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def main():
    # 命令行参数优先；没给参数就进对话模式
    if len(sys.argv) > 1:
        print("问：" + " ".join(sys.argv[1:]))
        print("答：" + ask(" ".join(sys.argv[1:])))
        return

    print("命令行 AI 助手，输入 q 退出。")
    while True:
        question = input("\n你：").strip()
        if question.lower() == "q":
            print("再见")
            break
        if not question:
            continue
        try:
            print("AI：" + ask(question))
        except Exception as exc:
            # 出错不崩，给出可读提示
            print("调用失败：%s：%s" % (type(exc).__name__, str(exc)[:120]))


if __name__ == "__main__":
    main()
