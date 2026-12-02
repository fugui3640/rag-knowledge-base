# -*- coding: utf-8 -*-
"""统一评测的共用的格式化工具（CSV / Markdown）。"""

import csv
from pathlib import Path

from retrieval_eval import K_VALUES, METHOD_NAMES, chunk_id


def fmt_levels(item):
    return "|".join(
        "L%d" % item["level"] if not item["duplicate"] else "L%d(重叠冗余)" % item["level"]
        for item in item
    )


def fmt_ranked(items):
    return " > ".join(
        "%s[%s, score=%s%s]" % (
            item["chunk_id"],
            "L%d" % item["level"],
            item["score"],
            ", 重叠冗余" if item["duplicate"] else "",
        )
        for item in items
    )


def fmt_gt(case):
    parts = []
    for intent in case["intents"]:
        levels = intent["levels"]
        parts.append(
            "%s=%s" % (intent["intent_id"], "/".join("%s(L%d)" % (k, v) for k, v in sorted(levels.items())))
        )
    return " ; ".join(parts)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def method_table(cases: list[dict], methods=("keyword", "embedding")) -> str:
    """逐题指标表（Markdown）。"""
    from retrieval_eval import REPORT_K
    lines = []
    header = ["题目", "问题"]
    for m in methods:
        short = "关键词" if m == "keyword" else "Embedding"
        header += ["%s Hit@%d" % (short, REPORT_K), "%s MRR@%d" % (short, REPORT_K)]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for case in cases:
        row = [case["id"], case["question"]]
        for m in methods:
            km = case["methods"][m]["k_metrics"][REPORT_K]
            row += [str(km["hit"]), "%.2f" % km["mrr"]]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
