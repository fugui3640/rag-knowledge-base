# -*- coding: utf-8 -*-
# 精排（Rerank）：用 BGE cross-encoder 对候选段落重排。
# 输入：问题和候选段落；输出：按“能否回答该问题”重新排序。
from fastembed.rerank.cross_encoder import TextCrossEncoder

RERANK_MODEL = 'BAAI/bge-reranker-base'
_encoder = None


def _get_encoder():
    global _encoder
    if _encoder is None:
        _encoder = TextCrossEncoder(model_name=RERANK_MODEL)
    return _encoder


def rerank(question, candidates, top_k=3, text_field='text'):
    """candidates: [{'filename','index','text', ...}]，返回重排后的前 top_k。"""
    if not candidates:
        return []
    enc = _get_encoder()
    docs = [c[text_field] for c in candidates]
    scores = list(enc.rerank(question, docs))
    ranked = sorted(zip(candidates, scores), key=lambda x: float(x[1]), reverse=True)
    out = []
    for item, score in ranked[:top_k]:
        enriched = dict(item)
        enriched['rerank_score'] = round(float(score), 4)
        out.append(enriched)
    return out