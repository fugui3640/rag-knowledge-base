from pathlib import Path
from rag import load_documents, split_text

# 获取项目目录
project_dir = Path(__file__).parent

# 读取所有知识库文档
documents = load_documents()

if not documents:
    print("没有找到知识库文档，请检查 knowledge.txt 和 uploads 目录。")
    raise SystemExit

lines = []
total_chunks = 0

for document in documents:
    filename = document["filename"]
    chunks = split_text(document["text"])

    lines.append("=" * 70)
    lines.append(f"文件名：{filename}")
    lines.append(f"片段数量：{len(chunks)}")
    lines.append("=" * 70)

    for index, chunk in enumerate(chunks, start=1):
        lines.append(f"\n文件：{filename}")
        lines.append(f"片段编号：{index}")
        lines.append("-" * 50)
        lines.append(chunk.strip())
        lines.append("")

    total_chunks += len(chunks)

# 保存片段清单
output_path = project_dir / "chunk_catalog.txt"
output_path.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

print("文档片段清单生成成功！")
print(f"文档数量：{len(documents)}")
print(f"片段总数：{total_chunks}")
print(f"保存位置：{output_path}")