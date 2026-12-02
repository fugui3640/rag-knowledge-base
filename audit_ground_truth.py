
import json
from embedding_search import retrieve_embedding_chunks

with open("test_questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

with open("vector_metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)

# 建立片段查询表
chunk_map = {
    (item["filename"], item["index"]): item["text"]
    for item in metadata
}

for item in questions:
    print("\n" + "=" * 80)
    print(f'{item["id"]}：{item["question"]}')

    print("\n【当前人工标注的原文】")

    for chunk in item["relevant_chunks"]:
        key = (chunk["filename"], chunk["chunk_index"])
        print(f"\n{key[0]} #{key[1]}")

        if key in chunk_map:
            print(chunk_map[key])
        else:
            print("警告：找不到这个片段！")

    print("\n【Embedding Top 2 原文】")

    results = retrieve_embedding_chunks(item["question"], top_k=2)

    for rank, result in enumerate(results, start=1):
        print(
            f'\n排名 {rank}：'
            f'{result["filename"]} #{result["index"]}'
            f' | 相似度 {result["score"]}'
        )
        print(result["text"])
