
import json
import numpy as np
from pathlib import Path
from fastembed import TextEmbedding
from rag import load_documents, split_text

MODEL_NAME = "BAAI/bge-small-zh-v1.5"

print("1. 正在读取知识库...")
documents = load_documents()

chunks = []

for doc in documents:
    if isinstance(doc, dict):
        filename = doc.get("filename", doc.get("name", "unknown.txt"))
        content = doc.get("text", doc.get("content", ""))
    elif isinstance(doc, (tuple, list)) and len(doc) >= 2:
        filename, content = doc[0], doc[1]
    else:
        raise ValueError(f"无法识别文档格式：{type(doc)}")

    if not content:
        raise ValueError(f"文档内容为空：{filename}")

    text_chunks = split_text(content, chunk_size=200, overlap=30)

    for index, text in enumerate(text_chunks):
        chunks.append({
            "filename": str(filename),
            "index": index,
            "text": text
        })

print(f"读取完成，共生成 {len(chunks)} 个文本片段。")

print("\n2. 正在加载 Embedding 模型...")
model = TextEmbedding(model_name=MODEL_NAME)

print("\n3. 正在生成向量...")
texts = [chunk["text"] for chunk in chunks]
embeddings = np.asarray(
    list(model.embed(texts)),
    dtype=np.float32
)

print("\n4. 正在保存索引...")
np.savez_compressed(
    "vector_index.npz",
    embeddings=embeddings
)

with open("vector_metadata.json", "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print("\n向量索引构建成功！")
print("文本片段数量：", len(chunks))
print("向量矩阵形状：", embeddings.shape)
print("向量索引文件：vector_index.npz")
print("文本元数据文件：vector_metadata.json")
