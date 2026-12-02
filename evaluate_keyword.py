# -*- coding: utf-8 -*-
"""关键词检索评测：复用 retrieval_eval.py 的统一指标（与 Embedding 完全同口径）。

输出：keyword_evaluation.csv / keyword_evaluation.md
"""

from pathlib import Path

from retrieval_eval import K_VALUES, REPORT_K, aggregate, run_evaluation
from eval_report import fmt_gt, fmt_ranked, method_table, write_csv, write_text

BASE_DIR = Path(__file__).parent
METHOD = "keyword"
TOP_K = 5
LABEL = "关键词检索"


def main():
    data = run_evaluation(top_k=TOP_K)
    cases = data["cases"]
    summary = aggregate(cases, METHOD)

    rows = []
    for case in cases:
        method = case["methods"][METHOD]
        km = method["k_metrics"][REPORT_K]
        rows.append({
            "id": case["id"],
            "question": case["question"],
            "ground_truth": fmt_gt(case),
            "overlap_groups": " ; ".join(" + ".join(g) for g in case["overlap_groups"]),
            f"retrieved_top{TOP_K}": fmt_ranked(method["raw_results"]),
            "deduped_top": " > ".join(method["deduped_ids"]),
            "dropped_overlap": ", ".join(method["dropped_overlap"]),
            f"Hit@{REPORT_K}": km["hit"],
            f"Precision@{REPORT_K}": round(km["precision"], 4),
            f"Recall@{REPORT_K}": round(km["recall"], 4),
            f"MRR@{REPORT_K}": round(km["mrr"], 4),
            f"MAP@{REPORT_K}": round(km["ap"], 4),
            f"nDCG@{REPORT_K}": round(km["ndcg"], 4),
            "level2/1/0": "%d/%d/%d" % (km["level2"], km["level1"], km["level0"]),
            "label_gaps": ", ".join(method["label_gaps"]),
        })
    write_csv(BASE_DIR / "keyword_evaluation.csv", rows)

    lines = ["# 关键词检索评测（统一 Ground Truth）", ""]
    lines.append("- 检索函数：rag.retrieve_chunks()，实际检索 Top-%d" % TOP_K)
    lines.append("- Ground Truth：relevant_chunks_v2.json（与 Embedding 评测完全相同）")
    lines.append("- 主指标 K：%d，其余 K 见 evaluation_all.csv" % REPORT_K)
    lines.append("")
    lines.append("| 指标 | 值 |")
    lines.append("|---|---|")
    for name, value in summary["by_k"][REPORT_K].items():
        lines.append("| %s | %.4f |" % (name.replace("@K", "@%d" % REPORT_K), value))
    lines.append("")
    lines.append("## 逐题")
    lines.append("")
    for case in cases:
        method = case["methods"][METHOD]
        km = method["k_metrics"][REPORT_K]
        lines.append("### %s %s" % (case["id"], case["question"]))
        lines.append("")
        lines.append("- Ground Truth：%s" % fmt_gt(case))
        lines.append("- 检索结果：%s" % fmt_ranked(method["raw_results"]))
        lines.append("- Hit@%d=%d  MRR@%d=%.2f  nDCG@%d=%.2f" % (REPORT_K, km["hit"], REPORT_K, km["mrr"], REPORT_K, km["ndcg"]))
        lines.append("")
    write_text(BASE_DIR / "keyword_evaluation.md", "\n".join(lines))

    print("关键词检索评测（K=%d）" % REPORT_K)
    for name, value in summary["by_k"][REPORT_K].items():
        print("  %-12s %.4f" % (name.replace("@K", ""), value))
    print("已写出：keyword_evaluation.csv / keyword_evaluation.md")


if __name__ == "__main__":
    main()