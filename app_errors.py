# -*- coding: utf-8 -*-
"""统一异常类型与 HTTP 状态码映射。

设计原则：
- 用户能修正的 → 4xx；服务端/上游故障 → 5xx
- 错误响应只返回稳定、无敏感信息的中文提示，详细信息只进日志
- 不吞异常：所有异常要么被转换为 HTTPException，要么向上抛出并记录堆栈
"""


class AppError(Exception):
    """业务异常基类。status_code / public_message / code 只能在此定义。"""

    status_code = 500
    code = 'internal_error'
    public_message = '服务器内部错误，请稍后重试或联系管理员。'


class InvalidInputError(AppError):
    """用户输入不合法（空问题、超长、格式错误）。"""
    status_code = 422
    code = 'invalid_input'
    public_message = '问题内容不合法，请检查后重试。'


class UnsupportedFileTypeError(AppError):
    """上传文件类型不支持。"""
    status_code = 400
    code = 'unsupported_file_type'
    public_message = '只支持 TXT 文件。'


class EmptyFileError(AppError):
    """上传文件为空。"""
    status_code = 400
    code = 'empty_file'
    public_message = '文件内容不能为空。'


class FileTooLargeError(AppError):
    """上传文件超过大小限制。"""
    status_code = 413
    code = 'file_too_large'
    public_message = '文件超过大小限制。'


class StorageError(AppError):
    """服务端本地存储故障（磁盘满、无写权限等）。"""
    status_code = 507
    code = 'storage_error'
    public_message = '服务器无法保存文件，请稍后重试或联系管理员。'


class KnowledgeBaseError(AppError):
    """知识库缺失或不可读（属于服务端配置问题）。"""
    status_code = 500
    code = 'knowledge_base_error'
    public_message = '知识库暂不可用，请稍后重试或联系管理员。'


class RetrievalError(AppError):
    """检索/Embedding/精排组件故障（模型加载失败、索引损坏、推理异常）。"""
    status_code = 500
    code = 'retrieval_error'
    public_message = '检索服务暂时不可用，请稍后重试。'


class UpstreamLLMError(AppError):
    """调用 DeepSeek 等上游模型服务失败。"""
    status_code = 502
    code = 'upstream_llm_error'
    public_message = 'AI 模型服务调用失败，请稍后重试。'


class UpstreamTimeoutError(AppError):
    """上游模型服务超时。"""
    status_code = 504
    code = 'upstream_timeout'
    public_message = 'AI 模型服务响应超时，请稍后重试。'


class ConfigError(AppError):
    """服务端配置缺失（如未设置 DEEPSEEK_API_KEY）。"""
    status_code = 503
    code = 'service_not_configured'
    public_message = '服务未正确配置（缺少 API Key），请联系管理员。'


def error_body(code: str, message: str, request_id: str = None) -> dict:
    """统一错误响应体。不含内部异常类型、路径、堆栈。"""
    body = {'error': {'code': code, 'message': message}}
    if request_id:
        body['error']['request_id'] = request_id
    return body