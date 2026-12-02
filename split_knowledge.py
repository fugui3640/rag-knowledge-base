
from pathlib import Path

# 读取知识库文档
project_dir = Path(__file__).parent
file_path = project_dir / "knowledge.txt"
text = file_path.read_text(encoding="utf-8")

# 设置切分参数
chunk_size = 200
overlap = 30

# 将文档切分成多个文本块
chunks = []
start = 0

while start < len(text):
    end = start + chunk_size
    chunk = text[start:end]
    chunks.append(chunk)

    if end >= len(text):
        break

    start = end - overlap

# 打印切分结果
print(f"文档总字符数：{len(text)}")
print(f"切分得到 {len(chunks)} 个文本块")

for i, chunk in enumerate(chunks, start=1):
    print(f"\n===== 第 {i} 个文本块 =====")
    print(chunk)
