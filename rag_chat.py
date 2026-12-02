
import os
from pathlib import Path
from openai import OpenAI

# 1. 检查 API Key
api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise RuntimeError(
        "没有读取到 DEEPSEEK_API_KEY，请先设置 API Key"
    )

client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

# 2. 读取知识库
project_dir = Path(__file__).parent
file_path = project_dir / "knowledge.txt"
text = file_path.read_text(encoding="utf-8")

# 3. 将文档切分成文本块
chunk_size = 200
overlap = 30
chunks = []
start = 0

while start < len(text):
    end = start + chunk_size
    chunks.append(text[start:end])

    if end >= len(text):
        break

    start = end - overlap

print(f"知识库读取成功，共切分为 {len(chunks)} 个文本块。")

# 4. 获取用户问题
question = input("\n请输入你的问题：").strip()

if not question:
    print("问题不能为空。")
    raise SystemExit

# 5. 用简单的中文字符匹配检索相关文本
clean_question = question.replace("？", "").replace("?", "").replace(" ", "")
keywords = list(dict.fromkeys(clean_question))

results = []

for i, chunk in enumerate(chunks):
    score = sum(chunk.lower().count(word.lower()) for word in keywords)
    results.append({
        "index": i + 1,
        "score": score,
        "text": chunk
    })

results.sort(key=lambda item: item["score"], reverse=True)

# 6. 选出匹配分数最高的文本块
top_results = [
    item for item in results[:2]
    if item["score"] > 0
]

if not top_results:
    print("没有检索到相关内容，暂时无法根据知识库回答。")
    raise SystemExit

context = "\n\n".join(
    f"文档片段 {item['index']}：\n{item['text']}"
    for item in top_results
)

print("\n检索到的相关内容：")
print(context)

# 7. 把检索结果交给 DeepSeek
print("\n正在生成回答，请稍候……")

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {
            "role": "system",
            "content": (
                "你是一个文档知识库问答助手。"
                "请优先依据用户提供的文档片段回答问题。"
                "如果文档没有提供足够信息，请明确说文档中没有相关依据，"
                "不要编造文档内容。"
            )
        },
        {
            "role": "user",
            "content": (
                f"用户问题：{question}\n\n"
                f"以下是检索到的文档片段：\n{context}\n\n"
                "请根据上述文档片段回答问题。"
            )
        }
    ],
    max_tokens=400,
    timeout=30
)

answer = response.choices[0].message.content

print("\n===== AI 回答 =====")
print(answer)
