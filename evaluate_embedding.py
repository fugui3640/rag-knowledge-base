
import json
import csv
from embedding_search import retrieve_embedding_chunks

TOP_K = 2

with open("test_questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

results = []

total_hit = 0
total_precision = 0
total_recall = 0
total_mrr = 0

for item in questions:
    question_id = item["id"]
    question = item["question"]
    relevant_chunks = item["relevant_chunks"]

    relevant_set = {
        (chunk["filename"], chunk["chunk_index"])
        for chunk in relevant_chunks
    }

    retrieved = retrieve_embedding_chunks(question, top_k=TOP_K)

    retrieved_set = {
        (chunk["filename"], chunk["index"])
        for chunk in retrieved
    }

    hits = retrieved_set & relevant_set

    hit = 1 if hits else 0
    precision = len(hits) / TOP_K
    recall = len(hits) / len(relevant_set) if relevant_set else 0

    reciprocal_rank = 0
    for rank, chunk in enumerate(retrieved, start=1):
        key = (chunk["filename"], chunk["index"])
        if key in relevant_set:
            reciprocal_rank = 1 / rank
            break

    total_hit += hit
    total_precision += precision
    total_recall += recall
    total_mrr += reciprocal_rank

    results.append({
        "id": question_id,
        "question": question,
        "relevant_chunks": str(sorted(relevant_set)),
        "retrieved_chunks": str([
            (chunk["filename"], chunk["index"])
            for chunk in retrieved
        ]),
        "hit": hit,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "mrr": round(reciprocal_rank, 4)
    })

count = len(questions)

print("\n========== Embedding 检索评测结果 ==========\n")

for result in results:
    print(
        f'{result["id"]} | '
        f'Hit@{TOP_K}={result["hit"]} | '
        f'Precision@{TOP_K}={result["precision"]:.2f} | '
        f'Recall@{TOP_K}={result["recall"]:.2f} | '
        f'MRR@{TOP_K}={result["mrr"]:.2f}'
    )

print("\n========== 总体指标 ==========")
print("测试题数量：", count)
print(f"Hit@{TOP_K}：{total_hit / count:.4f}")
print(f"Precision@{TOP_K}：{total_precision / count:.4f}")
print(f"Recall@{TOP_K}：{total_recall / count:.4f}")
print(f"MRR@{TOP_K}：{total_mrr / count:.4f}")

with open("embedding_evaluation.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\n评测报告已保存：embedding_evaluation.csv")
