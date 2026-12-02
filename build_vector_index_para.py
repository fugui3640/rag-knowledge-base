# -*- coding: utf-8 -*-
# 构建段落切分版向量索引（不覆盖原 vector_index.npz / vector_metadata.json）
import json
import numpy as np
from fastembed import TextEmbedding
from rag import load_documents
from rag_chunking import build_paragraph_chunks

MODEL_NAME = 'BAAI/bge-small-zh-v1.5'

print('1. 读取文档并按段落切分...')
chunks = []
for doc in load_documents():
    parts = build_paragraph_chunks(doc['filename'], doc['text'])
    print('   %s -> %d 段' % (doc['filename'], len(parts)))
    chunks.extend(parts)
print('总计 %d 段' % len(chunks))

print('2. 生成向量...')
model = TextEmbedding(model_name=MODEL_NAME)
embeddings = np.asarray(list(model.embed([c['text'] for c in chunks])), dtype=np.float32)

print('3. 保存...')
np.savez_compressed('vector_index_para.npz', embeddings=embeddings)
with open('vector_metadata_para.json', 'w', encoding='utf-8') as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)
print('完成：vector_index_para.npz', embeddings.shape, '| vector_metadata_para.json', len(chunks))