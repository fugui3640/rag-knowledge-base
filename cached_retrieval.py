# -*- coding: utf-8 -*-
# 带缓存的检索入口：命中则跳过关键词检索、向量检索与精排。
import time
import retrieval_cache
from two_stage_retrieval import retrieve_two_stage
from logging_config import get_logger

logger = get_logger("app.cache")


def retrieve_cached(question, top_k=5, recall_n=15):
    """返回 (results, meta)；meta = {'cache_hit', 'retrieval_ms'}。"""
    t0 = time.perf_counter()
    key = retrieval_cache.cache_key(question, top_k, recall_n)
    cached = retrieval_cache.get_by_key(key)
    if cached is not None:
        ms = round((time.perf_counter() - t0) * 1000, 2)
        logger.info("缓存命中 问题长度=%d 命中片段=%d 耗时=%.2fms", len(question), len(cached), ms)
        return cached, {'cache_hit': True, 'retrieval_ms': ms}

    results = retrieve_two_stage(question, top_k=top_k, recall_n=recall_n)
    retrieval_cache.put_by_key(key, results)
    ms = round((time.perf_counter() - t0) * 1000, 2)
    logger.info("缓存未命中 问题长度=%d 召回=%d 返回=%d 耗时=%.0fms", len(question), recall_n, len(results), ms)
    return results, {'cache_hit': False, 'retrieval_ms': ms}