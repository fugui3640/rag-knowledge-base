# -*- coding: utf-8 -*-
"""检索结果缓存。

设计要点：
1. 缓存键 = 规范化问题 + 知识库内容指纹 + 检索配置指纹 + 本次调用参数(top_k, recall_n)。
   知识库、检索配置或调用参数任一变化，键就变化，旧缓存自然不可达。
2. 知识库指纹用文件内容 sha1，不用修改时间。
3. 只缓存检索与精排结果（片段、顺序、分数），不缓存模型回答。
4. LRU，容量固定，超出淘汰最久未用。
"""
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import rag

BASE_DIR = Path(__file__).parent

RETRIEVAL_CONFIG = {
    'chunker': 'paragraph+section_prefix',
    'keyword_scorer': 'rag.extract_keywords/v1',
    'embedding_model': 'BAAI/bge-small-zh-v1.5',
    'fusion': 'rrf',
    'reranker_model': 'BAAI/bge-reranker-base',
}

MAX_ENTRIES = 256
_cache = OrderedDict()
_stats = {'hit': 0, 'miss': 0}


def _normalize(question):
    q = ' '.join(str(question).split()).strip()
    return q.replace('？', '?')


def knowledge_fingerprint():
    h = hashlib.sha1()
    for doc in rag.load_documents():
        h.update(doc['filename'].encode('utf-8'))
        h.update(b'\x00')
        h.update(doc['text'].encode('utf-8'))
        h.update(b'\x00')
    return h.hexdigest()[:16]


def config_fingerprint():
    return hashlib.sha1(json.dumps(RETRIEVAL_CONFIG, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()[:16]


def cache_key(question, top_k=5, recall_n=15):
    return (_normalize(question), knowledge_fingerprint(), config_fingerprint(), int(top_k), int(recall_n))


def get_by_key(key):
    if key in _cache:
        _cache.move_to_end(key)
        _stats['hit'] += 1
        return _cache[key]
    _stats['miss'] += 1
    return None


def put_by_key(key, results):
    _cache[key] = results
    _cache.move_to_end(key)
    while len(_cache) > MAX_ENTRIES:
        _cache.popitem(last=False)


def stats():
    total = _stats['hit'] + _stats['miss']
    return {
        'hit': _stats['hit'],
        'miss': _stats['miss'],
        'hit_rate': round(_stats['hit'] / total, 3) if total else 0.0,
        'size': len(_cache),
        'max': MAX_ENTRIES,
        'knowledge_fp': knowledge_fingerprint(),
        'config_fp': config_fingerprint(),
    }


def clear():
    _cache.clear()
    _stats['hit'] = 0
    _stats['miss'] = 0