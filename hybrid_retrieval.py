# -*- coding: utf-8 -*-
# 混合召回（顺序合并版）：关键词与向量各自 Top-5 交替取，避免 RRF 让两路都靠后的结果挤掉单路第一。
import rag
from rag_chunking import build_paragraph_chunks
from para_keyword_search import rank_chunks
from para_embedding_search import retrieve_para_embedding


def _paragraph_chunks():
    chunks = []
    for doc in rag.load_documents():
        chunks.extend(build_paragraph_chunks(doc['filename'], doc['text']))
    return chunks


def retrieve_hybrid(question, top_k=5, per_method=5, strategy='interleave'):
    chunks = _paragraph_chunks()
    kw = rank_chunks(question, chunks, top_k=per_method)
    emb = retrieve_para_embedding(question, top_k=per_method)
    seen = set()
    merged = []
    if strategy == 'interleave':
        # 交替：关键词1、向量1、关键词2、向量2 ……
        for i in range(max(len(kw), len(emb))):
            for source, items in (('keyword', kw), ('embedding', emb)):
                if i < len(items):
                    item = items[i]
                    key = (item['filename'], item['index'])
                    if key in seen:
                        continue
                    seen.add(key)
                    merged.append({'filename': item['filename'], 'index': item['index'],
                                   'score': item.get('score'), 'text': item['text'],
                                   'source': source, 'rank_in_source': i + 1})
    elif strategy == 'keyword_first':
        for source, items in (('keyword', kw), ('embedding', emb)):
            for rank, item in enumerate(items, start=1):
                key = (item['filename'], item['index'])
                if key in seen:
                    continue
                seen.add(key)
                merged.append({'filename': item['filename'], 'index': item['index'],
                               'score': item.get('score'), 'text': item['text'],
                               'source': source, 'rank_in_source': rank})
    else:
        # RRF
        boost = {'keyword': {}, 'embedding': {}}
        for source, items in (('keyword', kw), ('embedding', emb)):
            for rank, item in enumerate(items, start=1):
                boost[source][(item['filename'], item['index'])] = 1.0 / (60 + rank)
        pool = {}
        for source, items in (('keyword', kw), ('embedding', emb)):
            for rank, item in enumerate(items, start=1):
                key = (item['filename'], item['index'])
                pool.setdefault(key, {'item': item, 'score': 0.0})
                pool[key]['score'] += boost[source][key]
        merged = [{'filename': k[0], 'index': k[1], 'score': v['item'].get('score'),
                   'text': v['item']['text'], 'source': 'fused', 'rank_in_source': 0,
                   'fusion_score': v['score']} for k, v in pool.items()]
        merged.sort(key=lambda it: it['fusion_score'], reverse=True)
    return merged[:top_k]