
import json
from embedding_search import retrieve_embedding_chunks

with open("test_questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

for item in questions:
    question_id = item["id"]
    question = item["question"]

    relevant_chunks = item["relevant_chunks"]

    print("\n" + "=" * 70)
    print(f"{question_id}：{question}")

    print("\n【人工标注的相关片段】")

    for chunk in relevant_chunks:
        print(
            f'\n{chunk["filename"]} #{chunk["chunk_index"]}'
        )

    print("\n【Embedding 实际检索结果】")

    results = retrieve_embedding_chunks(question, top_k=2)

    for rank, result in enumerate(results, start=1):
        print(f'\n排名：{rank}')
        print(f'文件：{result["filename"]}')
        print(f'片段：{result["index"]}')
        print(f'相似度：{result["score"]}')
        print(f'原文：{result["text"]}')
