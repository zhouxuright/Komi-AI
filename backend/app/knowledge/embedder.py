"""
共享 FastEmbed embedder 单例。

FastEmbed 在首次向量化时加载 ONNX 模型（bge-small 常驻约 100–150 MB）。
如果每处调用各自 new 一个 embedder，就会建立多个 ONNX 会话，
在 512 MB 实例上极易 OOM。这里统一收敛为进程级单例。
"""

from functools import lru_cache
from typing import Any

from app.core.config import settings


@lru_cache(maxsize=1)
def get_shared_embedder() -> Any:
    from agno.embedder.fastembed import FastEmbedEmbedder

    return FastEmbedEmbedder(id=settings.FASTEMBED_MODEL)
