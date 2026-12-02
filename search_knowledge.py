
from pathlib import Path

# 1. 读取文档
project_dir = Path(__file__).parent
file_path = project_dir / "knowledge.txt"
text = file_path.read_text(encoding="utf-8")

# 2. 切分文档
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

# 3. 输入问题
question = input("请输入你想查询的问题：")

# 4. 提取问题中的关键词
keywords = [
    word.strip()
    for word in question.replace("？", "").replace("?", "").replace("，", " ").replace(",", " ").split()
    if word.strip()
]

# 额外提取中文连续文本中的单个字符，便于入门阶段做简单匹配
if len(keywords) <= 2:
    keywords = list(question.replace("？", "").replace("?", "").replace(" ", ""))

# 5. 给每个文本块计算匹配分数
results = []

for i, chunk in enumerate(chunks):
    score = sum(
        chunk.lower().count(word.lower())
        for word in keywords
    )

    results.append({
        "index": i + 1,
        "score": score,
        "text": chunk
    })

# 6. 按匹配分数从高到低排序
results.sort(key=lambda item: item["score"], reverse=True)

# 7. 输出最相关的文本块
print("\n===== 检索结果 =====")

if not results or results[0]["score"] == 0:
    print("没有找到匹配内容，请尝试使用文档中的关键词提问。")
else:
    for result in results[:2]:
        if result["score"] > 0:
            print(f"\n文本块编号：{result['index']}")
            print(f"匹配分数：{result['score']}")
            print(result["text"])
