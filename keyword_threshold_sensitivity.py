# -*- coding: utf-8 -*-
"""
关键词检索阈值口径敏感性分析（真实调用 rag.retrieve_chunks）。

rag.retrieve_chunks 有一个硬编码门槛：score >= 3 的片段才会进入候选。
这会直接改变“能否检索到”的结论，所以这里记录该实现事实，并给出不同阈值下的影响，
用于说明指标变化的来源（而不是通过调参把分数做高）。

输出：keyword_threshold_sensitivity.csv
"""

from pathlib import Path

import rag
from retrieval_eval import (
    K_VALUES,
    REPORT_K,
    dedupe_overlaps,
    evaluate_question,
    load_chunk_table,
    load_manual_labels,
    load_questions,
    score_ranking,
)
from eval_report import write_csv

BASE_DIR = Path(__file__).parent


def keyword_ranking(question: str, threshold: int) -> list[dict]:
    """按 rag.extract_keywords 的同一套关键词规则重新打分，只改变阈值；确保与原函数同分同序。"""
    documents = rag.load_documents()
    full_terms, bigrams = rag.extract_keywords(question)
    results = []
    for document in documents:
        chunks = rag.split_text(document["text"])
        for i, chunk in enumerate(chunks):
            content = chunk.lower()
            matched_terms = [t for t in full_terms if t in content]
            matched_bigrams = [w for w in bigrams if w in content]
            score = len(matched_terms) * 3 + len(matched_bigrams)
            if score >= threshold:
                results.append({"filename": document["filename"], "index": i, "score": score})
    results.sort(key=lambda item: item["score"], reverse=True)
    return results


def main():
    questions = load_questions()
    labels = load_manual_labels()["questions"]
    chunk_table = load_chunk_table()

    # 先确认：阈值 3 时，重算排序与原函数 Top-5 完全一致
    for item in questions:
        original = rag.retrieve_chunks(item["question"], top_k=5)
        recomputed = keyword_ranking(item["question"], 3)[:5]
        a = [(r["filename"], r["index"], r["score"]) for r in original]
        b = [(r["filename"], r["index"], r["score"]) for r in recomputed]
        if a != b:
            raise SystemExit("重算排序与原 rag.retrieve_chunks 不一致：%s" % item["id"])
    print("校验通过：重算的关键词排序与原 rag.retrieve_chunks 完全一致")

    rows = []
    for threshold in (1, 2, 3, 4, 5):
        cases = []
        for item in questions:
            q_labels = labels[item["id"]]
            intents = [
                {
                    "intent_id": g["intent_id"],
                    "description": g.get("description", ""),
                    "levels": {(c["filename"], c["chunk_index"]): c["level"] for c in g["chunks"]},
                    "primary": {(c["filename"], c["chunk_index"]) for c in g["chunks"] if c["level"] == 2},
                }
                for g in q_labels["intents"]
            ]
            ranked = keyword_ranking(item["question"], threshold)[:5]
            deduped, _ = dedupe_overlaps([(r["filename"], r["index"]) for r in ranked], q_labels.get("overlap_groups", []))
            metrics = {k: score_ranking(intents, deduped, k) for k in K_VALUES}
            cases.append({"id": item["id"], "metrics": metrics})
        n = len(cases)
        summary = {
            "Hit@K": sum(c["metrics"][REPORT_K]["hit"] for c in cases) / n,
            "Precision@K": sum(c["metrics"][REPORT_K]["precision"] for c in cases) / n,
            "Recall@K": sum(c["metrics"][REPORT_K]["recall"] for c in cases) / n,
            "MRR@K": sum(c["metrics"][REPORT_K]["mrr"] for c in cases) / n,
            "nDCG@K": sum(c["metrics"][REPORT_K]["ndcg"] for c in cases) / n,
        }
        empty = sum(1 for c in cases if c["metrics"][REPORT_K]["top_k_ids"] == [])
        rows.append({
            "threshold": threshold if threshold != 3 else "3（当前实现）",
            f"Hit@{REPORT_K}": round(summary["Hit@K"], 4),
            f"Precision@{REPORT_K}": round(summary["Precision@K"], 4),
            f"Recall@{REPORT_K}": round(summary["Recall@K"], 4),
            f"MRR@{REPORT_K}": round(summary["MRR@K"], 4),
            f"nDCG@{REPORT_K}": round(summary["nDCG@K"], 4),
            "top_k 为空的题数": empty,
        })
    write_csv(BASE_DIR / "keyword_threshold_sensitivity.csv", rows)
    print("已写出：keyword_threshold_sensitivity.csv")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()