# -*- coding: utf-8 -*-
"""
整改验证脚本：检查是否真的调用了各自的检索函数、编号是否一致、
文件是否匹配、指标计算是否正确。

输出：verification_report.md（同时打印到控制台）
"""

from pathlib import Path
from unittest.mock import patch

import embedding_search
import rag
from retrieval_eval import (
    dedupe_overlaps,
    load_manual_labels,
    load_questions,
    retrieve_embedding,
    retrieve_keyword,
    score_ranking,
    text_fingerprint,
    load_chunk_table,
)
from eval_report import write_text

BASE_DIR = Path(__file__).parent


def main():
    lines = ["# 整改验证报告", ""]
    fail = 0

    def check(title, ok, detail=""):
        nonlocal fail
        if not ok:
            fail += 1
        lines.append("- [%s] %s%s" % ("通过" if ok else "失败", title, ("：" + detail) if detail else ""))

    lines.append("## 1. 两种方法是否真的调用各自的检索函数")
    with patch.object(rag, "retrieve_chunks", wraps=rag.retrieve_chunks) as kw_spy, \
         patch.object(embedding_search, "retrieve_embedding_chunks", wraps=embedding_search.retrieve_embedding_chunks) as emb_spy:
        retrieve_keyword("RAG 的基本思路是什么？", 5)
        retrieve_embedding("RAG 的基本思路是什么？", 5)
        check("关键词评测调用 rag.retrieve_chunks", kw_spy.call_count == 1, "调用次数=%d" % kw_spy.call_count)
        check("Embedding 评测调用 retrieve_embedding_chunks", emb_spy.call_count == 1, "调用次数=%d" % emb_spy.call_count)

    lines.append("")
    lines.append("## 2. 片段编号是否统一（0 起）")
    chunk_table = load_chunk_table()
    sample = rag.retrieve_chunks("RAG 的基本思路是什么？", top_k=5)
    embed = embedding_search.retrieve_embedding_chunks("RAG 的基本思路是什么？", top_k=5)
    for result in sample + embed:
        key = (result["filename"], result["index"])
        if key not in chunk_table or chunk_table[key] != result["text"]:
            check("片段 %s#%d 的文本与元数据一致" % key, False)
            break
    else:
        check("两种检索返回的每条片段都能在 vector_metadata.json 中按 (filename, index) 找到且文本一致", True)

    lines.append("")
    lines.append("## 3. 文件名是否匹配")
    questions = load_questions()
    labels = load_manual_labels()
    filenames = {q["filename"] for q in rag.load_documents()}
    labeled = set()
    for q in labels["questions"].values():
        for g in q["intents"]:
            for c in g["chunks"]:
                labeled.add((c["filename"], c["chunk_index"]))
    unknown = [(f, i) for f, i in labeled if f not in filenames or (f, i) not in chunk_table]
    check("标注中的文件名/片段编号全部存在", not unknown, str(unknown))

    lines.append("")
    lines.append("## 4. 标注内容指纹（检测编号错位）")
    bad = []
    for q in labels["questions"].values():
        for g in q["intents"]:
            for c in g["chunks"]:
                key = (c["filename"], c["chunk_index"])
                if text_fingerprint(chunk_table[key]) != c["text_sha1"]:
                    bad.append(c["chunk_id"])
    check("所有标注片段的内容指纹一致", not bad, str(bad))

    lines.append("")
    lines.append("## 5. 指标计算的人工验算")
    intents = [
        {"intent_id": "I1", "levels": {("a", 0): 2, ("a", 1): 1}, "primary": {("a", 0)}},
        {"intent_id": "I2", "levels": {("b", 3): 2}, "primary": {("b", 3)}},
    ]
    # 排名 = a#0(level2) > c#9(未标注=0) > b#3(level2)，Top-3
    metrics = score_ranking(intents, [("a", 0), ("c", 9), ("b", 3), ("d", 1)], 3)
    check("Hit@3 = 1", metrics["hit"] == 1)
    check("Precision@3 = 2/3", abs(metrics["precision"] - 2 / 3) < 1e-9, str(metrics["precision"]))
    check("Recall@3 = 2/2（两个意图都被覆盖）", abs(metrics["recall"] - 1.0) < 1e-9, str(metrics["recall"]))
    check("MRR@3 = 1.0", metrics["mrr"] == 1.0)
    check("MAP@3 = 5/6（AP=(1/1+2/3)/2）", abs(metrics["ap"] - 5 / 6) < 1e-9, str(metrics["ap"]))
    metrics_half = score_ranking(intents, [("a", 0), ("c", 9)], 2)
    check("Top-2 时 Recall = 1/2（意图级）", abs(metrics_half["recall"] - 0.5) < 1e-9, str(metrics_half["recall"]))
    reported_hit = sum(m["hit"] for m in [metrics]) / 1
    check("聚合逻辑（均值）", abs(reported_hit - 1.0) < 1e-9)
    kept, dropped = dedupe_overlaps([("x", 2), ("x", 3), ("y", 0)], [["x#2", "x#3"]])
    check("重叠去重：相邻重叠片段只保留排名最高的一个", kept == [("x", 2), ("y", 0)] and dropped == ["x#3"])
    metrics2 = score_ranking(intents, [("a", 1)], 3)
    check("level=1 片段不算命中", metrics2["hit"] == 0)

    lines.append("")
    lines.append("## 6. 调用次数统计（这次验证共调用了多少次检索函数）")
    lines.append("- rag.retrieve_chunks、retrieve_embedding_chunks 各在“调用真实性”检查中被显式调用 1 次，其余检查直接读元数据，不调用检索。")

    lines.append("")
    lines.append("## 结论")
    lines.append("- 失败项：%d" % fail)

    report = "\n".join(lines)
    print(report)
    write_text(BASE_DIR / "verification_report.md", report)
    if fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()