# -*- coding: utf-8 -*-
"""
检索评测统一框架（关键词检索 / Embedding 检索共用）

设计要点
1. 两种检索方法只在这里计算指标，保证测试问题、Ground Truth、K 值、指标定义完全一致。
2. 评测不调用任何大模型 API，完全可重复。
3. 人工标注采用内容级相关性分级：
       0 = 不相关
       1 = 部分相关（提供部分信息，或与高相关片段高度重叠）
       2 = 能直接支持回答
   并允许一个标注意图（intent）对应多个片段（multi-chunk ground truth）。
4. 重叠片段去重：同一回答要点的相邻重叠片段只计有效答案一次。
5. 检索结果来自两个方法各自的检索函数：
       关键词      rag.retrieve_chunks()
       Embedding  embedding_search.retrieve_embedding_chunks()
"""
from __future__ import annotations

import hashlib
import json
from math import log2
from pathlib import Path

BASE_DIR = Path(__file__).parent

# ---------------- 数据与标注文件 ----------------

QUESTIONS_FILE = BASE_DIR / "test_questions.json"
MANUAL_LABELS_FILE = BASE_DIR / "relevant_chunks_v2.json"

# 历史标注（二元、唯一片段），只用于"新旧标注对比"，不作为正式评测标准
LEGACY_QUESTIONS_FILE = BASE_DIR / "test_questions_before_correction.json"

# ---------------- 统一评测参数 ----------------

K_VALUES = (1, 2, 3, 5)      # 两种方法共用同一组 K
REPORT_K = 3                 # 报告的"主 K"；所有 K 的结果都会输出
MIN_LABELED_DEPTH = 5        # 标注池必须覆盖两种方法各自 Top-5（防止只看检索结果标注）
WEAK_SUPPORT_WARN = 2        # 相关片段数 <= 2 的题目在标记文件中给出提示

LEVEL_NAMES = {0: "不相关", 1: "部分相关", 2: "直接支持"}

METHOD_NAMES = {
    "keyword": "关键词检索 (rag.retrieve_chunks)",
    "embedding": "Embedding 检索 (embedding_search.retrieve_embedding_chunks)",
}


# ---------------- 基础工具 ----------------

def chunk_id(filename: str, chunk_index: int) -> str:
    """统一 chunk ID：filename + chunk_index（0 起，与向量索引一致）。"""
    return f"{filename}#{chunk_index}"


def text_fingerprint(text: str) -> str:
    """片段内容指纹，用于检测标注落到了错误编号上。"""
    normalized = " ".join(text.split())
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12]


def load_questions() -> list[dict]:
    with open(QUESTIONS_FILE, "r", encoding="utf-8-sig") as f:
        questions = json.load(f)
    if not questions:
        raise ValueError("测试集为空")
    ids = [q["id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("测试集存在重复题目 ID")
    return questions


def load_manual_labels() -> dict:
    with open(MANUAL_LABELS_FILE, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def load_chunk_table() -> dict:
    """返回 {(filename, chunk_index): text}，直接读取向量索引使用的同一份元数据。"""
    with open(BASE_DIR / "vector_metadata.json", "r", encoding="utf-8-sig") as f:
        metadata = json.load(f)
    return {(item["filename"], item["index"]): item["text"] for item in metadata}


def parse_cid(cid: str) -> tuple:
    filename, _, index = cid.rpartition("#")
    return filename, int(index)


# ---------------- 标注解析 / 合法性校验 ----------------

def parse_annotations(q_labels: dict) -> list[dict]:
    """把人工标注展开成意图列表，每个意图包含一个或多个相关片段。"""
    intents = []
    for group in q_labels["intents"]:
        levels = {}
        for chunk in group["chunks"]:
            key = (chunk["filename"], chunk["chunk_index"])
            level = int(chunk["level"])
            if level not in LEVEL_NAMES:
                raise ValueError(f'{q_labels["id"]} / {group["intent_id"]} 相关性等级非法：{level}')
            if key in levels and levels[key] != level:
                raise ValueError(f'{q_labels["id"]} 中 {chunk_id(*key)} 出现在多个意图且等级冲突')
            levels[key] = level
        if 2 not in levels.values():
            raise ValueError(f'{q_labels["id"]} / {group["intent_id"]} 没有任何 level=2 的片段')
        intents.append({
            "intent_id": group["intent_id"],
            "description": group.get("description", ""),
            "levels": levels,
            "primary": {key for key, level in levels.items() if level == 2},
        })
    return intents


def validate_annotations(questions: list[dict], labels: dict, chunk_table: dict) -> dict:
    """校验标注与知识库片段的一致性、覆盖深度、题目与标注是否同步。"""
    errors = []
    warnings = []

    if not str(labels.get("labels_version", "")).startswith("v2"):
        errors.append("标注文件版本不是 v2")

    label_map = labels.get("questions", {})
    question_ids = [q["id"] for q in questions]
    label_ids = list(label_map.keys())
    if question_ids != label_ids:
        errors.append(f"题目与标注的题目集合/顺序不一致：题目={question_ids} 标注={label_ids}")

    for item in questions:
        qid = item["id"]
        if qid not in label_map:
            continue
        q_labels = label_map[qid]
        if q_labels.get("question") != item["question"]:
            errors.append(f"{qid} 标注文件中的问题与 test_questions.json 不一致")

        for group in q_labels["intents"]:
            if not group.get("reviewed_chunks"):
                errors.append(f"{qid}/{group.get('intent_id')} 缺少 reviewed_chunks")
                continue
            for cid in group["reviewed_chunks"]:
                if "#" not in cid:
                    errors.append(f"{qid}/{group['intent_id']} reviewed_chunks 格式错误：{cid}")
            for chunk in group["chunks"]:
                key = (chunk["filename"], chunk["chunk_index"])
                if key not in chunk_table:
                    errors.append(f"{qid} 标注片段 {chunk_id(*key)} 在知识库中不存在")
                    continue
                expected = chunk.get("text_sha1")
                actual = text_fingerprint(chunk_table[key])
                if not expected:
                    errors.append(f"{qid} 标注片段 {chunk_id(*key)} 缺少 text_sha1 内容指纹")
                elif expected != actual:
                    errors.append(f"{qid} 标注片段 {chunk_id(*key)} 的内容指纹不匹配（编号可能错位）")

        # 待确认条目：记录了人工看过但未放入任何意图的片段（例如只有 level=1 无法计入 Recall）
        for chunk in q_labels.get("pending_review", []):
            key = (chunk["filename"] if "filename" in chunk else parse_cid(chunk["chunk_id"])[0],
                   chunk["chunk_index"] if "chunk_index" in chunk else parse_cid(chunk["chunk_id"])[1])
            if key not in chunk_table:
                errors.append(f"{qid} 待确认片段 {chunk_id(*key)} 在知识库中不存在")

        primary_count = sum(
            1 for g in q_labels["intents"] for c in g["chunks"] if int(c["level"]) == 2
        )
        if primary_count <= WEAK_SUPPORT_WARN:
            warnings.append(f"{qid} 只有 {primary_count} 个 level=2 片段，本题指标对该片段很敏感")

    return {"errors": errors, "warnings": warnings}


def reviewed_set(q_labels: dict) -> set:
    reviewed = set()
    for group in q_labels["intents"]:
        for cid in group.get("reviewed_chunks", []):
            reviewed.add(parse_cid(cid))
    for chunk in q_labels.get("pending_review", []):
        if "chunk_id" in chunk:
            reviewed.add(parse_cid(chunk["chunk_id"]))
        else:
            reviewed.add((chunk["filename"], chunk["chunk_index"]))
    return reviewed


def coverage_gaps(intents: list[dict], method_results: dict, reviewed: set, depth: int,
                  gap_notes: dict = None) -> list[str]:
    """两种方法并集 Top-`depth` 中，没有被人工看过的片段。

    非空说明标注池没有覆盖两种检索实际返回的片段，可能是在"看着检索结果标注"。
    """
    union = set()
    for method, results in method_results.items():
        union.update((r["filename"], r["index"]) for r in results[:depth])
    for intent in intents:
        union |= intent["primary"]
    gaps = sorted(chunk_id(*key) for key in union if key not in reviewed)
    return [cid for cid in gaps if not (gap_notes and cid in gap_notes)]

# ---------------- 检索器适配（真实调用两种检索函数） ----------------

def adapt_results(raw_results: list[dict]) -> list[dict]:
    """把检索函数原始输出统一成 [{filename, index, score, text}]。"""
    return [
        {
            "filename": item["filename"],
            "index": int(item["index"]),
            "score": item["score"],
            "text": item["text"],
        }
        for item in raw_results
    ]


def retrieve_keyword(question: str, top_k: int) -> list[dict]:
    import rag
    return adapt_results(rag.retrieve_chunks(question, top_k=top_k))


def retrieve_embedding(question: str, top_k: int) -> list[dict]:
    import embedding_search
    return adapt_results(embedding_search.retrieve_embedding_chunks(question, top_k=top_k))


RETRIEVERS = {
    "keyword": retrieve_keyword,
    "embedding": retrieve_embedding,
}

_DEPTH_CACHE: dict = {}


def retrieve(method: str, question: str, top_k: int, chunk_table: dict, qid: str) -> list[dict]:
    """带缓存的检索调用；同时校验返回片段必须存在于知识库且文本一致。"""
    cache_key = (method, question, top_k)
    if cache_key not in _DEPTH_CACHE:
        results = RETRIEVERS[method](question, top_k)
        for result in results:
            key = (result["filename"], result["index"])
            if key not in chunk_table:
                raise ValueError(f"{qid}/{method} 返回了知识库中不存在的片段：{chunk_id(*key)}")
            if result["text"] != chunk_table[key]:
                raise ValueError(f"{qid}/{method} 返回片段 {chunk_id(*key)} 的文本与元数据不一致（编号错位）")
        _DEPTH_CACHE[cache_key] = results
    return _DEPTH_CACHE[cache_key]


# ---------------- 指标计算（两种方法共用同一套函数） ----------------

def level_of(intents: list[dict], key: tuple) -> int:
    for intent in intents:
        if key in intent["levels"]:
            return intent["levels"][key]
    return 0


def dedupe_overlaps(ranked_keys: list[tuple], overlap_groups: list[list[str]]) -> tuple:
    """同一重叠组只保留排名最高的片段作为该要点的代表；返回 (去重后序列, 被去除的重叠片段)。"""
    group_of = {}
    for group in overlap_groups:
        gid = " + ".join(group)
        for cid in group:
            group_of[cid] = gid
    seen = set()
    kept, dropped = [], []
    for key in ranked_keys:
        cid = chunk_id(*key)
        gid = group_of.get(cid)
        if gid is not None:
            if gid in seen:
                dropped.append(cid)
                continue
            seen.add(gid)
        kept.append(key)
    return kept, dropped


def score_ranking(intents: list[dict], ranked: list[tuple], k: int) -> dict:
    """单题在给定 K 下的二元 + 分级指标（ranked 为去重后的有效结果序列）。"""
    ranked = ranked[:k]
    flags = [1 if level_of(intents, key) == 2 else 0 for key in ranked]

    hit = 1 if any(flags) else 0
    precision = sum(flags) / k

    covered = sum(1 for intent in intents if any(key in intent["primary"] for key in ranked))
    recall = covered / len(intents)

    ap = 0.0
    hit_so_far = 0
    for rank, flag in enumerate(flags, start=1):
        if flag:
            hit_so_far += 1
            ap += hit_so_far / rank
    if hit_so_far:
        ap /= hit_so_far

    rr = 0.0
    for rank, flag in enumerate(flags, start=1):
        if flag:
            rr = 1 / rank
            break

    # 分级 nDCG：gain(level=2)=1，gain(level=1)=0；IDCG 为标注中 level=2 片段的理想排序
    dcg = sum(
        (1 if level_of(intents, key) == 2 else 0) / log2(rank + 1)
        for rank, key in enumerate(ranked, start=1)
    )
    ideal_count = min(sum(len(intent["primary"]) for intent in intents), k)
    idcg = sum(1 / log2(rank + 1) for rank in range(1, ideal_count + 1))
    ndcg = dcg / idcg if idcg else 0.0

    levels = [level_of(intents, key) for key in ranked]

    return {
        "top_k_ids": [chunk_id(*key) for key in ranked],
        "levels": levels,
        "hit": hit,
        "precision": precision,
        "recall": recall,
        "ap": ap,
        "mrr": rr,
        "ndcg": ndcg,
        "level2": levels.count(2),
        "level1": levels.count(1),
        "level0": levels.count(0),
    }


def counted_sequence(raw_results: list[dict], intents: list[dict], overlap_groups: list[list[str]]) -> list[dict]:
    """在原始排名上标注等级，并把重叠组的后继片段标记为重复（不重复计入有效答案）。"""
    group_of = {}
    for group in overlap_groups:
        gid = " + ".join(group)
        for cid in group:
            group_of[cid] = gid
    seen = set()
    sequence = []
    for result in raw_results:
        cid = chunk_id(result["filename"], result["index"])
        gid = group_of.get(cid)
        duplicate = gid is not None and gid in seen
        if gid is not None:
            seen.add(gid)
        sequence.append({
            "chunk_id": cid,
            "filename": result["filename"],
            "index": result["index"],
            "score": result["score"],
            "level": level_of(intents, (result["filename"], result["index"])),
            "duplicate": duplicate,
            "group": gid,
        })
    return sequence


def counted_ground_truth(overlap_groups: list[list[str]], intents: list[dict]) -> set:
    """计数口径下的有效答案集合：每个重叠组只算一个代表。"""
    group_of = {}
    for group in overlap_groups:
        for cid in group:
            group_of[cid] = " + ".join(group)
    counted = set()
    for intent in intents:
        for key in intent["primary"]:
            cid = chunk_id(*key)
            counted.add(group_of.get(cid, cid))
    return counted


def score_counted(sequence: list[dict], intents: list[dict], overlap_groups: list[list[str]]) -> dict:
    """计数口径指标：重复要点不重复计数，且分母不包含被去除的冗余片段。"""
    counted_gt = counted_ground_truth(overlap_groups, intents)
    kept = [item for item in sequence if not item["duplicate"]]
    flags = [1 if item["level"] == 2 else 0 for item in kept]
    counted_hit_ids = {item["group"] or item["chunk_id"] for item in kept if item["level"] == 2}
    return {
        "hit": 1 if flags else 0,
        "precision": sum(flags) / len(sequence) if sequence else 0.0,
        "recall": len(counted_hit_ids & counted_gt) / len(counted_gt) if counted_gt else 0.0,
        "rr": next((1 / rank for rank, flag in enumerate(flags, start=1) if flag), 0.0),
        "counted_gt": sorted(counted_gt),
    }

# ---------------- 单题评测流程 ----------------

def evaluate_question(item: dict, q_labels: dict, chunk_table: dict, top_k: int, gap_notes: dict = None) -> dict:
    qid = item["id"]
    question = item["question"]

    # 真实调用两种检索函数（不经过任何包装/替换）
    raw = {
        "keyword": retrieve("keyword", question, top_k, chunk_table, qid),
        "embedding": retrieve("embedding", question, top_k, chunk_table, qid),
    }

    intents = parse_annotations(q_labels)
    overlap_groups = q_labels.get("overlap_groups", [])
    reviewed = reviewed_set(q_labels)

    result = {
        "id": qid,
        "question": question,
        "intents_in_recall": len(intents),
        "pending_review": q_labels.get("pending_review", []),
        "intents": [
            {
                "intent_id": intent["intent_id"],
                "description": intent["description"],
                "levels": {chunk_id(*k): v for k, v in sorted(intent["levels"].items())},
            }
            for intent in intents
        ],
        "overlap_groups": overlap_groups,
        "reviewed_count": len(reviewed),
        "methods": {},
    }

    for method in ("keyword", "embedding"):
        results = raw[method]
        ranked_keys = [(r["filename"], r["index"]) for r in results]
        deduped, dropped = dedupe_overlaps(ranked_keys, overlap_groups)

        k_metrics = {}
        for k in K_VALUES:
            depth = max(k, top_k)
            depth_results = retrieve(method, question, depth, chunk_table, qid)
            depth_keys = [(r["filename"], r["index"]) for r in depth_results]
            depth_deduped, _ = dedupe_overlaps(depth_keys, overlap_groups)
            k_metrics[k] = score_ranking(intents, depth_deduped, k)

        sequence = counted_sequence(results, intents, overlap_groups)
        counted = score_counted(sequence, intents, overlap_groups)
        checked = score_ranking(intents, deduped, len(deduped))

        result["methods"][method] = {
            "raw_results": sequence,
            "deduped_ids": [chunk_id(*key) for key in deduped],
            "dropped_overlap": dropped,
            "k_metrics": k_metrics,
            "checked_metrics": checked,
            "counted_metrics": counted,
            "label_gaps": coverage_gaps(intents, raw, reviewed, MIN_LABELED_DEPTH, gap_notes),
        }

    return result


# ---------------- 汇总 ----------------

def aggregate(cases: list[dict], method: str) -> dict:
    n = len(cases)
    summary = {"by_k": {}, "checked": {}, "counted": {}}
    for k in K_VALUES:
        metrics = [c["methods"][method]["k_metrics"][k] for c in cases]
        summary["by_k"][k] = {
            "Hit@K": sum(m["hit"] for m in metrics) / n,
            "Precision@K": sum(m["precision"] for m in metrics) / n,
            "Recall@K": sum(m["recall"] for m in metrics) / n,
            "MRR@K": sum(m["mrr"] for m in metrics) / n,
            "MAP@K": sum(m["ap"] for m in metrics) / n,
            "nDCG@K": sum(m["ndcg"] for m in metrics) / n,
        }
    checked = [c["methods"][method]["checked_metrics"] for c in cases]
    summary["checked"] = {
        "Precision(检查集)": sum(m["precision"] for m in checked) / n,
        "Recall(检查集, 按意图)": sum(m["recall"] for m in checked) / n,
        "MRR(检查集)": sum(m["mrr"] for m in checked) / n,
    }
    counted = [c["methods"][method]["counted_metrics"] for c in cases]
    summary["counted"] = {
        "Hit(计数口径)": sum(m["hit"] for m in counted) / n,
        "Precision(计数口径)": sum(m["precision"] for m in counted) / n,
        "Recall(计数口径)": sum(m["recall"] for m in counted) / n,
        "MRR(计数口径)": sum(m["rr"] for m in counted) / n,
    }
    return summary


def run_evaluation(top_k: int = 5) -> dict:
    """跑完整评测。top_k 是实际调用检索函数的深度，同时覆盖 K_VALUES 中所有 K。"""
    if top_k < max(K_VALUES):
        raise ValueError(f"top_k 至少为 {max(K_VALUES)}，否则无法计算所有 K 的指标")

    questions = load_questions()
    labels = load_manual_labels()
    chunk_table = load_chunk_table()

    validation = validate_annotations(questions, labels, chunk_table)
    if validation["errors"]:
        raise SystemExit("标注校验失败，评测中止：" + chr(10) + chr(10).join(validation["errors"]))

    label_map = labels["questions"]
    gap_notes = labels.get("label_gap_notes", {})
    cases = [
        evaluate_question(q, label_map[q["id"]], chunk_table, top_k, gap_notes.get(q["id"], {}))
        for q in questions
    ]

    return {
        "cases": cases,
        "validation": validation,
        "top_k": top_k,
        "questions": questions,
        "labels": labels,
    }