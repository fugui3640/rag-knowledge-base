# -*- coding: utf-8 -*-
# 段落切分版 Embedding 检索（独立于 embedding_search.py，不覆盖原索引）
import json
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

MODEL_NAME = 'BAAI/bge-small-zh-v1.5'
# 用绝对路径，避免从其他工作目录启动时找不到索引文件
BASE_DIR = Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / 'vector_index_para.npz'
META_PATH = BASE_DIR / 'vector_metadata_para.json'

_model = None
_embeddings = None
_metadata = None


def _load():
    global _model, _embeddings, _metadata
    if _model is None:
        _model = TextEmbedding(model_name=MODEL_NAME)
    if _embeddings is None:
        data = np.load(INDEX_PATH)
        _embeddings = data['embeddings']
    if _metadata is None:
        with open(META_PATH, 'r', encoding='utf-8') as f:
            _metadata = json.load(f)


def reload_index():
    """重建索引后调用：丢弃内存中的旧索引，下次检索重新从磁盘加载。

    模型对象保留复用（加载成本高），只清空向量与元数据。
    """
    global _embeddings, _metadata
    _embeddings = None
    _metadata = None


def retrieve_para_embedding(question, top_k=5):
    _load()
    query = '为这个句子生成表示以用于检索相关文章：' + question
    qv = np.asarray(list(_model.embed([query]))[0], dtype=np.float32)
    norms = np.linalg.norm(_embeddings, axis=1)
    sims = np.dot(_embeddings, qv) / (norms * np.linalg.norm(qv) + 1e-10)
    order = np.argsort(sims)[::-1][:top_k]
    out = []
    for i in order:
        chunk = _metadata[int(i)]
        out.append({'filename': chunk['filename'], 'index': chunk['index'],
                    'score': round(float(sims[i]), 4), 'text': chunk['text']})
    return out