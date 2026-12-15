"""
共享 FastEmbed embedder 单例。

注意：agno 自带的 FastEmbedEmbedder.get_embedding 每次调用都会 new 一个
TextEmbedding，等于每做一次向量化就重新加载一遍 ONNX 模型（常驻约
100–170 MB）。在 512 MB 的实例上，连续几次检索就会 OOM，而且会留下
多个未释放的 ORT 会话。这里改为整个进程只加载一次模型并复用。
"""

import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from agno.embedder.base import Embedder

from app.core.config import settings

_model_lock = threading.Lock()
_model: Any = None


def _get_model() -> Any:
    """惰性加载进程级 TextEmbedding：只有真正做向量化时才占内存。"""
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is None:
            from fastembed import TextEmbedding

            # threads=1：限制 ONNX Runtime 的工作线程与内存池，避免在
            # 小规格实例上单次请求把内存顶穿。
            _model = TextEmbedding(
                model_name=settings.FASTEMBED_MODEL,
                threads=settings.FASTEMBED_THREADS,
            )
    return _model


@dataclass
class SharedFastEmbedEmbedder(Embedder):
    """与 agno Embedder 接口兼容，但所有调用方共用同一个 ONNX 会话。"""

    id: str = settings.FASTEMBED_MODEL
    dimensions: int = 384  # bge-small-en-v1.5

    def get_embedding(self, text: str) -> List[float]:
        vectors = list(_get_model().embed([text]))
        if not vectors:
            return []
        vector = vectors[0]
        return vector.tolist() if hasattr(vector, "tolist") else list(vector)

    def get_embedding_and_usage(self, text: str) -> Tuple[List[float], Optional[Dict]]:
        return self.get_embedding(text), None


@lru_cache(maxsize=1)
def get_shared_embedder() -> SharedFastEmbedEmbedder:
    return SharedFastEmbedEmbedder()
