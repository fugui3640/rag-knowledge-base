# -*- coding: utf-8 -*-
"""统一日志配置（仅使用标准库 logging）。

设计：
1. 控制台输出 INFO 及以上；文件输出 INFO 及以上。
2. 文件使用 RotatingFileHandler 轮转：单文件 5 MB，保留 5 个历史文件。
3. 提供 sanitize() 用于遮蔽敏感信息（API Key），业务层记录前必须过滤。
4. 统一格式：时间 | 级别 | 模块 | 消息
"""
import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

BASE_DIR = Path(__file__).parent
LOG_DIR = BASE_DIR / 'logs'
LOG_FILE = LOG_DIR / 'app.log'

LOG_FORMAT = '%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s'
DATE_FORMAT = '%Y-%m-%d %H:%M:%S'

MAX_BYTES = 5 * 1024 * 1024
BACKUP_COUNT = 5

_configured = False

# 敏感信息遮蔽规则
_SECRET_PATTERNS = [
    re.compile(r'sk-[A-Za-z0-9]{8,}'),
    re.compile(r'(?i)api[_-]?key\s*[=:]\s*\S+'),
    re.compile(r'(?i)authorization\s*[=:]\s*\S+'),
]


def sanitize(text) -> str:
    """遮蔽 API Key 等敏感串。所有写日志的文本都应经过它。"""
    if text is None:
        return ''
    s = str(text)
    for pattern in _SECRET_PATTERNS:
        s = pattern.sub('***', s)
    return s


def setup_logging(level=logging.INFO):
    """初始化根日志器；重复调用无副作用。"""
    global _configured
    if _configured:
        return logging.getLogger('app')

    LOG_DIR.mkdir(exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    file_handler = RotatingFileHandler(
        LOG_FILE, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding='utf-8'
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)

    root = logging.getLogger()
    root.setLevel(level)
    # 避免 uvicorn 重复挂载
    if not any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        root.addHandler(file_handler)
    if not any(type(h) is logging.StreamHandler for h in root.handlers):
        root.addHandler(console_handler)

    # 第三方库降噪
    for noisy in ('httpx', 'httpcore', 'huggingface_hub', 'urllib3'):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True
    return logging.getLogger('app')


def get_logger(name: str) -> logging.Logger:
    """获取带统一配置的日志器。"""
    setup_logging()
    return logging.getLogger(name)