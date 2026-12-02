
import json
import csv
from pathlib import Path

from rag import retrieve_chunks, load_documents


BASE_DIR = Path(__file__).parent
TEST_FILE = BASE_DIR / "test_questions.json"
OUTPUT_FILE = BASE_DIR / "retrieval_evaluation.csv"

TOP_K = 2


def evaluate():
    # 读取测试集
    with open(TEST_FILE, "r", encoding="utf-8-sig") as f:
        questions = json.load(f)

    if not questions:
        raise ValueError("测试集为空")

    # 获取真实知识库文件名，用于检查标注
    documents = load_documents()
    actual_filenames = {doc["filename"] for doc in documents}

    rows = []
    total_hit = 0
    total_precision = 0
    total_recall = 0
    total_mrr = 0

    for item in questions:
        question_id = item["id"]
        question = item["question"]

        # 人工标注的正确片段
        relevant = {
            (chunk["filename"], chunk["chunk_index"])
            for chunk in item["relevant_chunks"]
        }

        unknown_files = {
            filename for filename, _ in relevant
            if filename not in actual_filenames
        }
        if unknown_files:
            raise ValueError(
                f"{question_id} 中存在知识库找不到的文件名：{unknown_files}"
            )

        # 调用现有检索函数，不调用大模型
        results = retrieve_chunks(question, top_k=TOP_K)

        retrieved = [
            (result["filename"], result["index"])
            for result in results
        ]

        # 计算命中情况
        hits = [
            pair in relevant
            for pair in retrieved
        ]

        hit_count = sum(hits)

        hit_rate = 1 if hit_count > 0 else 0
        precision = hit_count / TOP_K
        recall = hit_count / len(relevant)

        # MRR：第一个正确结果排名的倒数
        reciprocal_rank = 0
        for rank, is_hit in enumerate(hits, start=1):
            if is_hit:
                reciprocal_rank = 1 / rank
                break

        total_hit += hit_rate
        total_precision += precision
        total_recall += recall
        total_mrr += reciprocal_rank

        retrieved_text = " | ".join(
            f"{filename}#{index}(score={result['score']})"
            for (filename, index), result in zip(retrieved, results)
        )

        relevant_text = " | ".join(
            f"{filename}#{index}"
            for filename, index in sorted(relevant)
        )

        rows.append({
            "id": question_id,
            "question": question,
            "relevant_chunks": relevant_text,
            "retrieved_chunks": retrieved_text,
            "hit": hit_rate,
            "precision_at_2": round(precision, 4),
            "recall_at_2": round(recall, 4),
            "mrr_at_2": round(reciprocal_rank, 4)
        })

        print(
            f"{question_id} | Hit@2={hit_rate} "
            f"| Precision@2={precision:.2f} "
            f"| Recall@2={recall:.2f} "
            f"| MRR@2={reciprocal_rank:.2f}"
        )

    # 保存逐题结果
    with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    count = len(questions)

    print("\n========== 总体评测结果 ==========")
    print(f"测试题数量：{count}")
    print(f"Hit@2：{total_hit / count:.4f}")
    print(f"Precision@2：{total_precision / count:.4f}")
    print(f"Recall@2：{total_recall / count:.4f}")
    print(f"MRR@2：{total_mrr / count:.4f}")
    print(f"\n逐题报告已保存：{OUTPUT_FILE}")


if __name__ == "__main__":
    evaluate()
