# -*- coding: utf-8 -*-
"""知识库更新：上传文档 + 重建索引 + 清理缓存。

供 FastAPI 接口与 Streamlit 前端共用，保证两套界面行为一致。

为什么上传后必须重建索引：
  关键词检索实时切分当前文档，能立刻看到新文件；
  向量检索读的是构建时的静态快照 vector_index_para.npz，看不到新文件。
  不重建会导致两路结果不一致，甚至同一 (filename, index) 指向不同文本。
"""
import io
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = PROJECT_DIR / "uploads"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5MB


def save_upload(filename: str, content: bytes) -> dict:
    """保存上传的 TXT 文件。返回保存信息。

    校验：类型、空文件、大小、目录穿越。
    """
    if not filename or not filename.lower().endswith(".txt"):
        raise ValueError("只支持 TXT 文件")
    if not content:
        raise ValueError("文件内容为空")
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("文件超过 %dMB" % (MAX_UPLOAD_BYTES // (1024 * 1024)))

    UPLOAD_DIR.mkdir(exist_ok=True)
    # 取 basename 防目录穿越
    safe_name = Path(filename).name
    target = UPLOAD_DIR / safe_name
    target.write_bytes(content)
    return {"filename": safe_name, "size": len(content), "path": str(target)}


def rebuild_index() -> dict:
    """重建段落向量索引，并让运行中的检索模块重新加载。

    返回构建统计：文档数、片段数。
    """
    # 延迟导入：模型加载较重，只在真正重建时导入
    import numpy as np
    from fastembed import TextEmbedding

    from rag import load_documents
    from rag_chunking import build_paragraph_chunks

    index_path = PROJECT_DIR / "vector_index_para.npz"
    meta_path = PROJECT_DIR / "vector_metadata_para.json"

    chunks = []
    for doc in load_documents():
        chunks.extend(build_paragraph_chunks(doc["filename"], doc["text"]))

    if not chunks:
        raise ValueError("知识库中没有可索引的内容")

    model = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5")
    embeddings = np.asarray(
        list(model.embed([c["text"] for c in chunks])), dtype=np.float32
    )

    np.savez_compressed(index_path, embeddings=embeddings)
    with open(meta_path, "w", encoding="utf-8") as f:
        import json
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    # 关键：清掉运行中的内存缓存，否则进程仍用旧索引/旧检索结果
    try:
        import para_embedding_search
        para_embedding_search.reload_index()
    except Exception:
        pass
    try:
        import retrieval_cache
        retrieval_cache.clear()
    except Exception:
        pass

    return {
        "documents": len(load_documents()),
        "chunks": len(chunks),
        "shape": list(embeddings.shape),
    }
