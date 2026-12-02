# -*- coding: utf-8 -*-
# 与索引无关的关键词打分器：沿用 rag.extract_keywords 的词元规则，
# 但不再写死 split_text，可以作用在任意 chunk 列表上。
# 原 rag.retrieve_chunks 保持不变（app.py 仍在用它）。
import rag


def rank_chunks(question, chunks, top_k=5, score_threshold=3):
    """chunks: [{'filename','index','text'}]，返回按分数排序的 Top-K。"""
    full_terms, bigrams = rag.extract_keywords(question)
    scored = []
    for chunk in chunks:
        content = chunk['text'].lower()
        matched_terms = [t for t in full_terms if t in content]
        matched_bigrams = [w for w in bigrams if w in content]
        score = len(matched_terms) * 3 + len(matched_bigrams)
        if score >= score_threshold:
            scored.append({'filename': chunk['filename'], 'index': chunk['index'],
                           'score': score, 'text': chunk['text']})
    scored.sort(key=lambda item: item['score'], reverse=True)
    return scored[:top_k]


def retrieve_para_keyword(question, top_k=5, chunks=None):
    """段落索引上的关键词检索。"""
    if chunks is None:
        from rag import load_documents
        from rag_chunking import build_paragraph_chunks
        chunks = []
        for doc in load_documents():
            chunks.extend(build_paragraph_chunks(doc['filename'], doc['text']))
    return rank_chunks(question, chunks, top_k)