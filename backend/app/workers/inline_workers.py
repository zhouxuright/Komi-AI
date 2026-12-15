"""
Copyright 2024-2026 Komi AI

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""在 web 进程内运行队列消费循环。

Render 免费计划没有 background worker：`render.yaml` 里只有 web 服务，
docker-compose 中的 knowledge_processor / faq_processor 容器在那边不存在，
任务会永远停在 pending（后台表现为 FAQ 导入进度条不动、知识库文档不解析）。

这里把同样的循环挂到 web 进程的 lifespan 上：

- 默认关闭 —— 本地和已有独立 worker 的部署双开会重复消费同一批任务；
- ``ENABLE_INLINE_WORKERS=true`` 时启动，knowledge / FAQ 各一个任务；
- 进程重启（部署、免费实例休眠）会中断处理中的任务，残留由
  ``faq_processor.reap_orphaned_jobs`` 在下一轮标记失败，不会永久卡住。
"""

import asyncio
from typing import List

from app.core.config import settings
from app.core.logger import get_logger

logger = get_logger(__name__)

_tasks: List[asyncio.Task] = []


async def _knowledge_loop(interval: int) -> None:
    """Poll the knowledge queue forever (same body as the worker container)."""
    from app.workers.knowledge_processor import run_processor

    while True:
        try:
            await run_processor()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Inline knowledge worker failed: {e}")
        await asyncio.sleep(max(5, interval))


def start_inline_workers() -> None:
    """Start the queue loops in this process. Idempotent; no-op when disabled."""
    if not settings.ENABLE_INLINE_WORKERS or _tasks:
        return

    from app.workers.faq_processor import run_faq_processor_loop

    _tasks.append(
        asyncio.create_task(
            _knowledge_loop(settings.INLINE_KNOWLEDGE_POLL_SECONDS),
            name="inline-knowledge-worker",
        )
    )
    _tasks.append(
        asyncio.create_task(
            run_faq_processor_loop(settings.INLINE_FAQ_POLL_SECONDS),
            name="inline-faq-worker",
        )
    )
    logger.info(
        "Inline queue workers started "
        f"(knowledge every {settings.INLINE_KNOWLEDGE_POLL_SECONDS}s, "
        f"FAQ every {settings.INLINE_FAQ_POLL_SECONDS}s)"
    )


def running_worker_names() -> List[str]:
    """Names of the loops alive in this process (exposed on /health)."""
    return [task.get_name() for task in _tasks if not task.done()]


async def stop_inline_workers() -> None:
    """Cancel the loops on shutdown so an in-flight job is reaped, not orphaned."""
    tasks, _tasks[:] = list(_tasks), []
    for task in tasks:
        task.cancel()
    for task in tasks:
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.warning(f"Inline worker stopped with error: {e}")
