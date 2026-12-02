# -*- coding: utf-8 -*-
"""
检索案例检查工具（关键词 + Embedding 共用）。

历史问题：本文件旧版本调用的是 rag.retrieve_chunks()（关键词检索），
却打印成 Embedding 结果。现在两种方法都真实调用各自的检索函数，并在
报告头部打印实际调用的函数名，便于核对。

用法：
    python inspect_retrieval_cases.py                 # 两种方法都看，深度 Top-5
    python inspect_retrieval_cases.py -k 10           # 自定义深度
    python inspect_retrieval_cases.py -q Q05 Q10      # 只看指定题目
    python inspect_retrieval_cases.py --method keyword

输出：
    - 控制台：逐题打印 Ground Truth（含每片 level 与人工判断依据）、两种方法返回的
      片段全文、等级、相似度/关键词分数、是否重叠冗余
    - retrieval_cases.md：同样的内容写入文件，便于逐条抽查
"""

import argparse
from pathlib import Path

from retrieval_eval import (
    MANUAL_LABELS_FILE,
    METHOD_NAMES,
    chunk_id,
    dedupe_overlaps,
    load_manual_labels,
    load_questions,
    parse_annotations,
    retrieve,
    load_chunk_table,
    parse_cid,
)
from eval_report import write_text

BASE_DIR = Path(__file__).parent


def parse_args():
    parser = argparse.ArgumentParser(description="检索案例检查（两种方法）")
    parser.add_argument("-k", "--top-k", type=int, default=5, help="每个方法展示前多少条")
    parser.add_argument("-q", "--questions", nargs="*", default=None, help="只检查这些题目 ID")
    parser.add_argument("--method", choices=["keyword", "embedding", "both"], default="both")
    return parser.parse_args()


def build_report(questions, labels, chunk_table, top_k, methods):
    lines = []
    lines.append("# 检索案例检查")
    lines.append("")
    lines.append("实际调用函数：")
    for m in methods:
        lines.append("- %s：`%s`" % (m, METHOD_NAMES[m]))
    lines.append("")
    lines.append("- Ground Truth 文件：%s" % MANUAL_LABELS_FILE.name)
    lines.append("- 展示深度：Top-%d" % top_k)
    lines.append("")

    for item in questions:
        qid = item["id"]
        question = item["question"]
        q_labels = labels["questions"][qid]
        intents = parse_annotations(q_labels)

        levels = {}
        notes = {}
        for intent in intents:
            levels.update(intent["levels"])
        pending = {}
        for group in q_labels["intents"]:
            for chunk in group["chunks"]:
                notes[(chunk["filename"], chunk["chunk_index"])] = chunk.get("note", "")
        for chunk in q_labels.get("pending_review", []):
            if "chunk_id" in chunk:
                key = parse_cid(chunk["chunk_id"])
            else:
                key = (chunk["filename"], chunk["chunk_index"])
            # 待确认条目：人工看过，但没有归入任何意图（不参与指标）
            if key not in levels:
                levels[key] = int(chunk.get("level", 0))
                pending[key] = chunk.get("note", "")
                notes[key] = pending[key]

        lines.append("=" * 80)
        lines.append("%s：%s" % (qid, question))
        lines.append("=" * 80)
        lines.append("")
        lines.append("【人工标注 Ground Truth】")
        for intent in intents:
            lines.append("- 意图 %s：%s" % (intent["intent_id"], intent["description"]))
            for key, level in sorted(intent["levels"].items(), key=lambda kv: -kv[1]):
                lines.append("    [L%d] %s — %s" % (level, chunk_id(*key), notes.get(key, "")))
        if q_labels.get("overlap_groups"):
            lines.append("- 重叠组（同一要点只计一次）：%s" % " ; ".join(" + ".join(g) for g in q_labels["overlap_groups"]))
        if pending:
            lines.append("- 待确认（人工看过，未计入指标）：%s" % " ; ".join(
                "%s L%d — %s" % (chunk_id(*k), levels[k], v) for k, v in pending.items()))
        lines.append("")

        for method in methods:
            results = retrieve(method, question, top_k, chunk_table, qid)
            ranked_keys = [(r["filename"], r["index"]) for r in results]
            _, dropped = dedupe_overlaps(ranked_keys, q_labels.get("overlap_groups", []))
            lines.append("【%s】Top-%d" % (METHOD_NAMES[method], top_k))
            for rank, result in enumerate(results, 1):
                cid = chunk_id(result["filename"], result["index"])
                level = levels.get((result["filename"], result["index"]))
                level_text = ["不相关", "部分相关", "直接支持"][level] if level is not None else "人工未标注"
                flag = "  ← 重叠冗余（同一要点已被更高排名片段代表）" if cid in dropped else ""
                lines.append("")
                lines.append("%2d. %s | score=%s | 人工等级：%s%s" % (rank, cid, result["score"], level_text, flag))
                lines.append("    " + result["text"].replace("\n", "\n    "))
            lines.append("")
    return "\n".join(lines)


def main():
    args = parse_args()
    questions = load_questions()
    labels = load_manual_labels()
    chunk_table = load_chunk_table()

    if args.questions:
        wanted = set(args.questions)
        questions = [q for q in questions if q["id"] in wanted]
        missing = wanted - {q["id"] for q in questions}
        if missing:
            raise SystemExit("找不到题目：%s" % missing)

    methods = ["keyword", "embedding"] if args.method == "both" else [args.method]
    report = build_report(questions, labels, chunk_table, args.top_k, methods)
    print(report)
    if not args.questions and args.method == "both":
        write_text(BASE_DIR / "retrieval_cases.md", report)
        print("\n[已写出完整检查报告] retrieval_cases.md")


if __name__ == "__main__":
    main()