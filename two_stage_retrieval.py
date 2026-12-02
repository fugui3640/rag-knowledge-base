# -*- coding: utf-8 -*-
# 两阶段检索：双塔粗筛 Top-N -> cross-encoder 精排 Top-K
import rag
from rag_chunking import build_paragraph_chunks
from para_keyword_search import rank_chunks
from para_embedding_search import retrieve_para_embedding
from rerank import rerank
from logging_config import get_logger

logger = get_logger("app.retrieval")


def _paragraph_chunks():
    chunks = []
    for doc in rag.load_documents():
        chunks.extend(build_paragraph_chunks(doc['filename'], doc['text']))
    return chunks


def retrieve_two_stage(question, top_k=3, recall_n=20):
    """阶段一：关键词 + 向量各取 Top-N 粗筛；阶段二：cross-encoder 精排。"""
    import time as _t
    t0 = _t.perf_counter()
    chunks = _paragraph_chunks()
    t1 = _t.perf_counter()
    kw = rank_chunks(question, chunks, top_k=recall_n)
    t2 = _t.perf_counter()
    emb = retrieve_para_embedding(question, top_k=recall_n)
    t3 = _t.perf_counter()

    pool, seen = [], set()
    for source, items in (('keyword', kw), ('embedding', emb)):
        for rank, item in enumerate(items, start=1):
            key = (item['filename'], item['index'])
            if key in seen:
                continue
            seen.add(key)
            pool.append({'filename': item['filename'], 'index': item['index'],
                         'text': item['text'], 'source': source, 'rank_in_source': rank,
                         'score': item.get('score')})
    t4 = _t.perf_counter()
    ranked = rerank(question, pool, top_k=top_k)
    t5 = _t.perf_counter()
    logger.info("两阶段检索 语料=%d段 关键词召回=%d 向量召回=%d 候选=%d 精排=%d | 分块=%.0fms 关键词=%.0fms 向量=%.0fms 精排=%.0fms 总计=%.0fms",
                len(chunks), len(kw), len(emb), len(pool), len(ranked),
                (t1-t0)*1000, (t2-t1)*1000, (t3-t2)*1000, (t5-t4)*1000, (t5-t0)*1000)
    return ranked