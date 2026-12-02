
import os
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from openai import OpenAI

from rag import answer_with_rag
from logging_config import get_logger, sanitize
from app_errors import (
    AppError, ConfigError, EmptyFileError, FileTooLargeError, KnowledgeBaseError, RetrievalError,
    StorageError, UnsupportedFileTypeError, UpstreamLLMError, UpstreamTimeoutError, error_body,
)

logger = get_logger("app.api")


# =========================
# 1. 项目基础配置
# =========================

app = FastAPI(
    title="企业知识库问答助手",
    description="""
## 接口说明

本服务提供大模型问答与知识库检索接口，共四个入口：

- **首页**：打开前端聊天页面
- **直接问答 `/chat`**：不查知识库，直接问大模型
- **知识库问答 `/rag`**：先从上传的文档里检索证据，再让模型只依据证据回答，并返回来源
- **上传文档 `/upload`**：上传 TXT 文件，系统自动切分并重建索引，传完立刻可以问

## 页面按钮对照（英文 → 中文）

| 英文按钮 | 中文意思 |
|---|---|
| Try it out | 点它才能填参数（不点输入框是锁住的） |
| Request body | 请求内容，填 `{"question": "实习生每周要保证多少小时？"}` |
| Execute | 执行，点完下面出结果 |
| Response body | 服务器返回的结果（答案、来源、耗时都在里面） |
| 200 / 422 | 成功 / 参数格式不对 |

## 演示问题

`实习生每周要保证多少小时？`（答案只存在于已上传的文档中）
""",
    version="1.0",
)

# 当前项目所在目录
project_dir = Path(__file__).parent

# 网页文件目录
static_dir = project_dir / "static"

# 上传文件保存目录
upload_dir = project_dir / "uploads"
upload_dir.mkdir(exist_ok=True)

@app.middleware("http")
async def log_requests(request, call_next):
    request_id = uuid.uuid4().hex[:8]
    # 存到 state，供异常处理器读取（异常响应读不到 response header）
    request.state.request_id = request_id
    start = time.perf_counter()
    logger.info("[%s] 请求开始 %s %s", request_id, request.method, request.url.path)
    try:
        response = await call_next(request)
    except Exception:
        elapsed = (time.perf_counter() - start) * 1000
        logger.exception("[%s] 请求异常 %s %s 耗时=%.1fms", request_id, request.method, request.url.path, elapsed)
        raise
    elapsed = (time.perf_counter() - start) * 1000
    logger.info("[%s] 请求结束 %s %s 状态码=%d 耗时=%.1fms",
                request_id, request.method, request.url.path, response.status_code, elapsed)
    response.headers["X-Request-ID"] = request_id
    return response


MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 单个文档上限 5MB


@app.exception_handler(AppError)
async def handle_app_error(request, exc):
    """业务异常：类型化状态码 + 安全提示，细节只进日志。"""
    request_id = getattr(request.state, 'request_id', None)
    logger.error("[%s] %s %s 业务异常 %s: %s", request_id, request.method, request.url.path, type(exc).__name__, sanitize(exc))
    return JSONResponse(
        status_code=exc.status_code,
        content=error_body(exc.code, exc.public_message, request_id),
    )


@app.exception_handler(HTTPException)
async def handle_http_exception(request, exc):
    """HTTPException 统一转成错误响应体；detail 视为已公开的提示。"""
    logger.warning("%s %s HTTP %d: %s", request.method, request.url.path, exc.status_code, sanitize(exc.detail))
    return JSONResponse(
        status_code=exc.status_code,
        content=error_body('http_error', str(exc.detail)),
    )


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request, exc):
    """请求体 / 参数校验失败（Pydantic）。"""
    logger.warning("%s %s 参数校验失败: %s", request.method, request.url.path, exc.errors()[:1])
    fields = ['.'.join(str(p) for p in e.get('loc', [])) for e in exc.errors()]
    return JSONResponse(
        status_code=422,
        content=error_body('invalid_input', '请求参数不合法：%s' % ', '.join(fields)),
    )


@app.exception_handler(Exception)
async def handle_unexpected(request, exc):
    """兜底：未分类异常只返回通用提示，完整堆栈进日志。"""
    logger.exception("%s %s 未预期异常 %s", request.method, request.url.path, type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content=error_body('internal_error', '服务器内部错误，请稍后重试或联系管理员。'),
    )


# 将 static 目录挂载为静态资源目录
app.mount(
    "/static",
    StaticFiles(directory=static_dir),
    name="static"
)


# =========================
# 2. DeepSeek API 配置
# =========================

api_key = os.getenv("DEEPSEEK_API_KEY")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
) if api_key else None


# =========================
# 3. 请求数据模型
# =========================

class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="你想问 AI 的问题"
    )


# =========================
# 4. 网页首页
# =========================

@app.get("/", summary="首页", description="打开前端聊天页面（Streamlit 之外的另一个网页入口）")
def home():
    # 禁止浏览器缓存首页，避免前端改动后仍拿到旧页面
    headers = {"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"}
    return FileResponse(static_dir / "index.html", headers=headers)


# =========================
# 5. 普通 AI 对话接口
# =========================

@app.post("/chat", summary="直接问答", description="不查知识库，直接调用大模型回答问题。请求体填 question（问题文本）。")
def chat(request: ChatRequest):

    if client is None:
        logger.error("/chat 未配置 DEEPSEEK_API_KEY")
        raise ConfigError('未配置 DEEPSEEK_API_KEY')

    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": "你是一名 AI 应用开发导师，回答简洁、具体。"
                },
                {
                    "role": "user",
                    "content": request.question
                }
            ],
            max_tokens=300,
            timeout=30
        )

        return {
            "question": request.question,
            "answer": response.choices[0].message.content
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("/chat 处理失败 异常=%s", type(e).__name__)
        name = type(e).__name__.lower()
        if 'timeout' in name:
            raise UpstreamTimeoutError('/chat 上游超时') from e
        raise UpstreamLLMError('/chat 上游调用失败') from e


# =========================
# 6. RAG 知识库问答接口
# =========================

@app.post("/rag", summary="知识库问答（带来源）", description="先从上传文档中检索证据，再让模型只依据证据回答。返回结果包含答案、命中的来源片段、检索耗时和缓存命中情况。请求体填 question。")
def rag_chat(request: ChatRequest):

    try:
        rag_start = time.perf_counter()
        result = answer_with_rag(request.question)
        logger.info("/rag 完成 问题长度=%d 证据数=%d 检索缓存命中=%s 检索耗时=%.0fms 总耗时=%.0fms",
                    len(request.question), len(result.get("sources", [])),
                    result.get("retrieval", {}).get("cache_hit"),
                    result.get("retrieval", {}).get("retrieval_ms", 0),
                    (time.perf_counter() - rag_start) * 1000)
        return result

    except AppError:
        raise
    except FileNotFoundError as e:
        logger.exception("/rag 知识库读取失败")
        raise KnowledgeBaseError('知识库文件不可读') from e
    except Exception as e:
        logger.exception("/rag 处理失败 异常=%s", type(e).__name__)
        raise RetrievalError('/rag 未分类异常') from e


# =========================
# 7. TXT 文档上传接口
# =========================

@app.post('/upload', summary="上传 TXT 文档", description="上传一个 TXT 文件，系统保存后自动切分并重建向量索引。上传成功后立刻可以问文档里的内容。")
async def upload_file(request: Request, file: UploadFile = File(...)):

    # 1) 文件类型
    if not file.filename or not file.filename.lower().endswith('.txt'):
        logger.warning('文档上传被拒 文件=%s 原因=类型不支持', file.filename)
        raise UnsupportedFileTypeError('不支持的文件类型')

    # 2) 先用声明的 Content-Length 早拒，避免超大文件先读进内存
    declared = request.headers.get('content-length')
    if declared and declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
        logger.warning('文档上传被拒 文件=%s 原因=声明大小超限 %sB', file.filename, declared)
        raise FileTooLargeError('文件超过 %dMB' % (MAX_UPLOAD_BYTES // (1024 * 1024)))

    # 3) 读取内容（读取失败属于客户端上传中断）
    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)
    except Exception as exc:
        logger.exception('文档读取失败 文件=%s', file.filename)
        raise StorageError('文件读取失败') from exc
    size = len(content)
    logger.info('文档上传 文件=%s 大小=%dB', file.filename, size)

    # 4) 空文件
    if not content:
        logger.warning('文档上传被拒 文件=%s 原因=内容为空', file.filename)
        raise EmptyFileError('文件内容为空')

    # 5) 实际大小限制（防止隐瞒 Content-Length）
    if size > MAX_UPLOAD_BYTES:
        logger.warning('文档上传被拒 文件=%s 原因=超过大小上限 %dB', file.filename, size)
        raise FileTooLargeError('文件超过 %dMB' % (MAX_UPLOAD_BYTES // (1024 * 1024)))

    # 6) 防目录穿越 + 写盘
    file_path = upload_dir / Path(file.filename).name
    try:
        file_path.write_bytes(content)
    except OSError as exc:
        logger.exception('文档保存失败 文件=%s', file_path.name)
        raise StorageError('文件保存失败') from exc
    logger.info('文档上传成功 文件=%s 保存路径=%s 大小=%dB', file.filename, file_path.name, size)

    # 自动重建向量索引：否则向量检索读的是旧快照，看不到新文档，
    # 与实时切分的关键词路结果不一致（同一编号还可能指向不同文本）。
    try:
        from knowledge_updater import rebuild_index as _rebuild_index
        index_stats = _rebuild_index()
        logger.info('上传后索引重建完成 文档=%d 片段=%d', index_stats['documents'], index_stats['chunks'])
    except Exception as exc:
        logger.exception('上传后索引重建失败')
        raise StorageError('文档已保存，但索引重建失败，请手动执行 python build_vector_index_para.py') from exc

    return {
        'message': '文件上传成功，索引已自动重建',
        'filename': file.filename,
        'size': size,
        'index': index_stats,
    }
