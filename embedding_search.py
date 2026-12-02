
import json
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
BASE_DIR = Path(__file__).resolve().parent

print("正在加载向量索引...")

data = np.load(BASE_DIR / "vector_index.npz")
embeddings = data["embeddings"]

with open(BASE_DIR / "vector_metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

print("正在加载 Embedding 模型...")
model = TextEmbedding(model_name=MODEL_NAME)


def retrieve_embedding_chunks(question, top_k=2):
    """根据语义相似度检索最相关的文本片段。"""

    query = "为这个句子生成表示以用于检索相关文章：" + question

    query_vector = np.asarray(
        list(model.embed([query]))[0],
        dtype=np.float32
    )

    # 计算余弦相似度
    embedding_norms = np.linalg.norm(embeddings, axis=1)
    query_norm = np.linalg.norm(query_vector)

    similarities = np.dot(embeddings, query_vector) / (
        embedding_norms * query_norm + 1e-10
    )

    # 按相似度从高到低排序
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:
        chunk = metadata[int(index)]

        results.append({
            "filename": chunk["filename"],
            "index": chunk["index"],
            "score": round(float(similarities[index]), 4),
            "text": chunk["text"]
        })

    return results


if __name__ == "__main__":
    while True:
        question = input("\n请输入问题（输入 q 退出）：")

        if question.strip().lower() == "q":
            break

        results = retrieve_embedding_chunks(question)

        print("\n检索结果：")

        for rank, item in enumerate(results, start=1):
            print(f"\n第 {rank} 条")
            print("文件：", item["filename"])
            print("片段编号：", item["index"])
            print("相似度：", item["score"])
            print("内容：", item["text"])
