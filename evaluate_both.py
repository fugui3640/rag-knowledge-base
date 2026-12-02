# -*- coding: utf-8 -*-
"""
统一评测入口：关键词检索 与 Embedding 检索 使用完全相同的
测试问题、Ground Truth、K 值、指标函数，跑完后输出：

    evaluation_all.csv              两种方法逐题指标（同一 K）
    evaluation_report.md           两种方法横向对比报告
    legacy_vs_new_ground_truth.csv 历史二元标注 vs 内容级分级标注 的对比

注意：不调用任何大模型 API，不修改 Ground Truth，不删除任何历史 CSV。
"""

import json
from pathlib import Path

from retrieval_eval import (
    K_VALUES,
    LEGACY_QUESTIONS_FILE,
    REPORT_K,
    aggregate,
    chunk_id,
    run_evaluation,
)
from eval_report import fmt_gt, fmt_ranked, method_table, write_csv, write_text

BASE_DIR = Path(__file__).parent
TOP_K = 5  # 实际调用检索函数的深度，覆盖 K_VALUES 中所有 K


def main():
    data = run_evaluation(top_k=TOP_K)
    cases = data["cases"]
    validation = data["validation"]

    summaries = {m: aggregate(cases, m) for m in ("keyword", "embedding")}

    # ---------- 逐题 CSV ----------
    rows = []
    for case in cases:
        row = {
            "id": case["id"],
            "question": case["question"],
            "ground_truth": fmt_gt(case),
            "overlap_groups": " ; ".join(" + ".join(g) for g in case["overlap_groups"]),
        }
        for m in ("keyword", "embedding"):
            method = case["methods"][m]
            km = method["k_metrics"][REPORT_K]
            prefix = "kw" if m == "keyword" else "emb"
            row.update({
                f"{prefix}_retrieved_top{TOP_K}": fmt_ranked(method["raw_results"]),
                f"{prefix}_deduped": " > ".join(method["deduped_ids"]),
                f"{prefix}_dropped_overlap": ", ".join(method["dropped_overlap"]),
                f"{prefix}_Hit@{REPORT_K}": km["hit"],
                f"{prefix}_Precision@{REPORT_K}": round(km["precision"], 4),
                f"{prefix}_Recall@{REPORT_K}": round(km["recall"], 4),
                f"{prefix}_MRR@{REPORT_K}": round(km["mrr"], 4),
                f"{prefix}_MAP@{REPORT_K}": round(km["ap"], 4),
                f"{prefix}_nDCG@{REPORT_K}": round(km["ndcg"], 4),
                f"{prefix}_level2/1/0": "%d/%d/%d" % (km["level2"], km["level1"], km["level0"]),
                f"{prefix}_label_gaps": ", ".join(method["label_gaps"]),
            })
        rows.append(row)
    write_csv(BASE_DIR / "evaluation_all.csv", rows)

    # ---------- 新 vs 旧 Ground Truth ----------
    legacy_rows = compare_legacy_ground_truth(cases)
    write_csv(BASE_DIR / "legacy_vs_new_ground_truth.csv", legacy_rows)

    # ---------- Markdown 报告 ----------
    write_text(BASE_DIR / "evaluation_report.md", build_markdown(cases, summaries, validation, legacy_rows))

    # ---------- 控制台摘要 ----------
    print_summary(cases, summaries, validation)


def compare_legacy_ground_truth(cases: list[dict]) -> list[dict]:
    """用历史二元标注（唯一片段）重新给同一批检索结果打分，量化"标注变化"的影响。"""
    with open(LEGACY_QUESTIONS_FILE, "r", encoding="utf-8-sig") as f:
        legacy = json.load(f)
    legacy_map = {
        item["id"]: {(c["filename"], c["chunk_index"]) for c in item["relevant_chunks"]}
        for item in legacy
    }

    rows = []
    for case in cases:
        legacy_rel = legacy_map.get(case["id"], set())
        row = {
            "id": case["id"],
            "legacy_ground_truth": " | ".join(chunk_id(*k) for k in sorted(legacy_rel)),
            "legacy_note": "历史标注为唯一/少量片段且存在编号偏移与内容不符，仅作对照",
        }
        for m in ("keyword", "embedding"):
            method = case["methods"][m]
            prefix = "kw" if m == "keyword" else "emb"
            hits = [item for item in method["raw_results"] if (item["filename"], item["index"]) in legacy_rel]
            shifted = [
                item for item in method["raw_results"]
                if (item["filename"], item["index"] - 1) in legacy_rel
            ]
            row[f"{prefix}_legacy_Hit@{TOP_K}"] = 1 if hits else 0
            row[f"{prefix}_legacy_Recall@{TOP_K}"] = round(len(hits) / len(legacy_rel), 4) if legacy_rel else 0
            row[f"{prefix}_legacy_MRR@{TOP_K}"] = 0
            for rank, item in enumerate(method["raw_results"], start=1):
                if (item["filename"], item["index"]) in legacy_rel:
                    row[f"{prefix}_legacy_MRR@{TOP_K}"] = round(1 / rank, 4)
                    break
            row[f"{prefix}_legacy_index+1_Hit"] = 1 if shifted else 0
            new_hit = case["methods"][m]["k_metrics"][REPORT_K]["hit"]
            row[f"{prefix}_new_Hit@{REPORT_K}"] = new_hit
            row[f"{prefix}_hit_changed"] = "%s -> %s" % (row[f"{prefix}_legacy_Hit@{TOP_K}"], new_hit)
        rows.append(row)
    return rows


def build_markdown(cases, summaries, validation, legacy_rows) -> str:
    lines = []
    lines.append("# 检索评测报告（关键词 vs Embedding，统一 Ground Truth）")
    lines.append("")
    lines.append("## 0. 本次运行说明")
    lines.append("")
    lines.append("- 测试题目：%d 道（与 test_questions.json 完全一致，未删题）" % len(cases))
    lines.append("- Ground Truth：relevant_chunks_v2.json（内容级分级标注，0/1/2，多意图）")
    lines.append("- 检索函数：关键词 `rag.retrieve_chunks()`，Embedding `embedding_search.retrieve_embedding_chunks()`")
    lines.append("- 实际检索深度：Top-%d（两种方法相同，覆盖 K=%s）" % (TOP_K, list(K_VALUES)))
    lines.append("- 主指标 K：%d；所有 K 的完整结果见 evaluation_all.csv" % REPORT_K)
    lines.append("- 评测过程不调用任何大模型 API，结果可重复")
    lines.append("")
    lines.append("## 1. 横向对比（同一测试集 / 同一 Ground Truth / 同一 K）")
    lines.append("")
    header = "| 指标 | 关键词检索 | Embedding 检索 |"
    for k in K_VALUES:
        if k == K_VALUES[0]:
            lines.append("")
            lines.append(header)
            lines.append("|---|---|---|")
        for name in ("Hit@K", "Precision@K", "Recall@K", "MRR@K", "MAP@K", "nDCG@K"):
            label = name.replace("@K", "@%d" % k)
            lines.append("| %s | %.4f | %.4f |" % (
                label, summaries["keyword"]["by_k"][k][name], summaries["embedding"]["by_k"][k][name]))
    lines.append("")
    lines.append("指标定义：")
    lines.append("")
    lines.append("- level=2 片段视为命中，level=1 只记入 nDCG 的标注池但不计增益（本版本 gain(1)=0，避免自称部分相关却不算命中）。")
    lines.append("- Precision@K = Top-K 去重后前 K 位中 level=2 片段数 / K。")
    lines.append("- Recall@K（按意图）：每个意图只要有一个 level=2 片段进入 Top-K 即算被覆盖，除以意图总数。")
    lines.append("- Hit@K：Top-K 中至少一个 level=2 片段。MRR@K：第一个 level=2 片段排名的倒数。")
    lines.append("- 重叠去重：同一重叠组内只保留排名最高的一段作为该要点的代表，后面的记为重叠冗余，不重复计为多个有效答案。")
    lines.append("")
    lines.append("## 2. 逐题结果（K=%d）" % REPORT_K)
    lines.append("")
    lines.append(method_table(cases))
    lines.append("")
    lines.append("## 3. Ground Truth 与逐题检索明细")
    lines.append("")
    for case in cases:
        lines.append("### %s %s" % (case["id"], case["question"]))
        lines.append("")
        for intent in case["intents"]:
            lines.append("- 意图 %s（%s）：%s" % (intent["intent_id"], intent["description"], "、".join(
                "%s=L%d" % (k, v) for k, v in sorted(intent["levels"].items()))))
        if case["overlap_groups"]:
            lines.append("- 重叠组：%s" % " ; ".join(" + ".join(g) for g in case["overlap_groups"]))
        for m in ("keyword", "embedding"):
            method = case["methods"][m]
            label = "关键词" if m == "keyword" else "Embedding"
            km = method["k_metrics"][REPORT_K]
            lines.append("")
            lines.append("**%s**：Hit@%d=%d，MRR@%d=%.2f，nDCG@%d=%.2f" % (label, REPORT_K, km["hit"], REPORT_K, km["mrr"], REPORT_K, km["ndcg"]))
            lines.append("")
            lines.append("- 返回顺序：%s" % fmt_ranked(method["raw_results"]))
            if method["dropped_overlap"]:
                lines.append("- 重叠冗余（已去重）：%s" % ", ".join(method["dropped_overlap"]))
            if method["label_gaps"]:
                lines.append("- ⚠ 人工未看过但又出现在 Top-%d 的片段：%s" % (5, ", ".join(method["label_gaps"])))
        lines.append("")
    lines.append("## 4. 历史二元标注 vs 内容级分级标注")
    lines.append("")
    lines.append("| 题目 | 历史标注 | 关键词 旧标注 Hit | 关键词 新标注 Hit | Embedding 旧标注 Hit | Embedding 新标注 Hit |")
    lines.append("|---|---|---|---|---|---|")
    for row in legacy_rows:
        lines.append("| %s | %s | %s | %s | %s | %s |" % (
            row["id"], row["legacy_ground_truth"],
            row[f"kw_legacy_Hit@{TOP_K}"], row[f"kw_new_Hit@{REPORT_K}"],
            row[f"emb_legacy_Hit@{TOP_K}"], row[f"emb_new_Hit@{REPORT_K}"]))
    lines.append("")
    lines.append("## 5. 标注校验")
    lines.append("")
    if validation["errors"]:
        lines.append("- 错误：%s" % validation["errors"])
    else:
        lines.append("- 标注校验全部通过（文件名、片段编号、内容指纹、意图完整性）")
    for w in validation["warnings"]:
        lines.append("- 提示：%s" % w)
    lines.append("")
    return "\n".join(lines)


def print_summary(cases, summaries, validation):
    print("=" * 72)
    print("统一评测：%d 道题，两种方法共用同一 Ground Truth（K=%s）" % (len(cases), list(K_VALUES)))
    print("=" * 72)
    for k in K_VALUES:
        print("")
        print("K=%d" % k)
        for name in ("Hit@K", "Precision@K", "Recall@K", "MRR@K", "MAP@K", "nDCG@K"):
            print("  %-12s 关键词=%.4f  Embedding=%.4f" % (
                name.replace("@K", ""), summaries["keyword"]["by_k"][k][name], summaries["embedding"]["by_k"][k][name]))
    print("")
    print("校验：", "通过" if not validation["errors"] else validation["errors"])
    for w in validation["warnings"]:
        print("  提示：", w)
    print("")
    print("已写出：evaluation_all.csv / evaluation_report.md / legacy_vs_new_ground_truth.csv")


if __name__ == "__main__":
    main()