
import os
import re
import time
from pathlib import Path

from openai import OpenAI

from logging_config import get_logger, sanitize
from app_errors import (
    ConfigError, KnowledgeBaseError, RetrievalError, UpstreamLLMError, UpstreamTimeoutError,
)

logger = get_logger("app.rag")

# OpenAI client 复用（避免每次请求重建连接池）
_client = None
_client_key = None


def _get_client(api_key):
    """按 API Key 缓存 client；Key 变化时自动重建。"""
    global _client, _client_key
    if _client is None or _client_key != api_key:
        _client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        _client_key = api_key
    return _client


def split_text(text: str, chunk_size: int = 200, overlap: int = 30) -> list[str]:
    """将文本切分为有重叠的文本块。"""
    if chunk_size <= 0:
        raise ValueError('chunk_size 必须为正整数')
    # 防止 overlap >= chunk_size 时 start 倒退导致死循环
    overlap = max(0, min(overlap, chunk_size - 1))
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def extract_keywords(question: str) -> tuple[set[str], set[str]]:
    """提取关键词和中文双字词。"""
    cleaned = question.lower()

    stop_phrases = [
        "请问", "告诉我", "是什么", "怎么样", "怎么", "如何",
        "请", "我的", "你的", "我们", "这个", "那个",
        "一下", "的", "是", "吗", "呢", "什么", "我", "你", "有"
    ]

    for phrase in stop_phrases:
        cleaned = cleaned.replace(phrase, "")

    tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", cleaned)

    full_terms = set()
    chinese_bigrams = set()

    for token in tokens:
        if re.fullmatch(r"[a-z0-9]+", token):
            full_terms.add(token)
        else:
            if len(token) >= 2:
                full_terms.add(token)

            for i in range(len(token) - 1):
                chinese_bigrams.add(token[i:i + 2])

    return full_terms, chinese_bigrams


def load_documents() -> list[dict]:
    """读取固定知识库和用户上传的 TXT 文档。"""
    project_dir = Path(__file__).parent
    upload_dir = project_dir / "uploads"

    file_paths = []

    # 保留原来的 knowledge.txt
    knowledge_file = project_dir / "knowledge.txt"
    if knowledge_file.exists():
        file_paths.append(knowledge_file)

    # 读取 uploads 文件夹中的 TXT 文件
    if upload_dir.exists():
        file_paths.extend(sorted(upload_dir.glob("*.txt")))

    documents = []

    for file_path in file_paths:
        text = file_path.read_text(encoding="utf-8-sig")

        if text.strip():
            documents.append({
                "filename": file_path.name,
                "text": text
            })

    return documents


def retrieve_chunks(question: str, top_k: int = 2) -> list[dict]:
    """从所有知识库文件中检索相关文本块。"""

    documents = load_documents()

    if not documents:
        raise FileNotFoundError("没有找到可用的 TXT 知识库文件")

    full_terms, bigrams = extract_keywords(question)
    results = []

    for document in documents:
        chunks = split_text(document["text"])

        for i, chunk in enumerate(chunks):
            content = chunk.lower()

            matched_terms = [
                term for term in full_terms if term in content
            ]
            matched_bigrams = [
                word for word in bigrams if word in content
            ]

            score = len(matched_terms) * 3 + len(matched_bigrams)

            if  score >= 3:
                results.append({
                    "filename": document["filename"],
                    # 片段编号统一为 0 起，与 build_vector_index.py / vector_metadata.json 保持一致
                    "index": i,
                    "score": score,
                    "text": chunk
                })

    results.sort(key=lambda item: item["score"], reverse=True)

    return results[:top_k]


def answer_with_rag(question: str) -> dict:
    """检索知识库，并调用 DeepSeek 生成回答。"""

    # 检索层：段落切分 + 关键词/向量混合粗筛 Top-15 + cross-encoder 精排取 Top-5
    # 深度实验（recall_depth_experiment.json）：Top-15 与 Top-20 效果相同，耗时低 22%
    # 检索结果带缓存（键含知识库内容指纹 + 检索配置），DeepSeek 回答不缓存
    from cached_retrieval import retrieve_cached
    try:
        results, retrieval_meta = retrieve_cached(question, top_k=5, recall_n=15)
    except (KnowledgeBaseError, RetrievalError):
        raise
    except FileNotFoundError as exc:
        logger.exception("检索知识库读取失败")
        raise KnowledgeBaseError('知识库文件不可读') from exc
    except Exception as exc:
        logger.exception("检索组件异常: %s", type(exc).__name__)
        raise RetrievalError('检索组件异常') from exc

    if not results:
        logger.warning("检索结果为空 问题长度=%d", len(question))
        return {
            "question": question,
            "answer": "知识库中没有检索到足够相关的内容，暂时无法根据现有文档回答。",
            "sources": [],
            "retrieval": retrieval_meta,
            "status": "no_result",
        }

    api_key = os.getenv("DEEPSEEK_API_KEY")

    if not api_key:
        raise ConfigError("没有读取到 DEEPSEEK_API_KEY")

    context = "\n\n".join(
        f"来源文件：{item['filename']}\n"
        f"文档片段 {item['index']}：\n{item['text']}"
        for item in results
    )

    client = _get_client(api_key)

    logger.info("DeepSeek 调用开始 问题长度=%d 证据数=%d", len(question), len(results))
    llm_start = time.perf_counter()
    try:
        response = _call_deepseek(client, question, context)
    except Exception as exc:
        llm_ms = (time.perf_counter() - llm_start) * 1000
        logger.exception("DeepSeek 调用失败 耗时=%.0fms 异常=%s", llm_ms, sanitize(type(exc).__name__))
        name = type(exc).__name__.lower()
        if 'timeout' in name:
            raise UpstreamTimeoutError('DeepSeek 调用超时') from exc
        raise UpstreamLLMError('DeepSeek 调用失败') from exc
    llm_ms = (time.perf_counter() - llm_start) * 1000
    logger.info("DeepSeek 调用完成 耗时=%.0fms", llm_ms)

    return {
        "question": question,
        "answer": response.choices[0].message.content,
        "sources": [
            {
                "filename": item["filename"],
                "chunk_index": item["index"],
                "text": item["text"],
                "score": item["score"],
                "rerank_score": item.get("rerank_score"),
            }
            for item in results
        ],
        "retrieval": retrieval_meta,
        "status": "ok",
    }


def _call_deepseek(client, question, context):
    return client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "你是文档知识库问答助手。"
                    "只能依据提供的文档片段回答。"
                    "如果片段不足以回答问题，请明确说明文档没有相关依据，"
                    "不要利用外部知识猜测答案。"
                )
            },
            {
                "role": "user",
                "content": (
                    f"用户问题：{question}\n\n"
                    f"检索到的文档片段：\n{context}"
                )
            }
        ],
        max_tokens=400,
        timeout=30
    )
