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

"""跨轮会话槽位（P0）。

订单号 / 邮箱 / 手机号 / 咨询产品这类"客户已经说过一次"的事实，不应该每轮都
重问，也不应该让模型从历史消息里自己去找。这里用正则从客户消息里抽取，存
Redis Hash（默认 7 天过期）；没有 Redis 时退回进程内字典（同样带 TTL）。

槽位只做两件事：
1. 拼进 system prompt（让模型知道"这个/它/我的订单"指什么）；
2. 作为关键词召回的高权重检索词（"这个到哪了"能命中那张订单页面）。

写入是 merge 语义：空值永远不覆盖已有值。
"""

import re
import threading
import time
from typing import Dict, List, Optional

from app.core.config import settings
from app.core.logger import get_logger
from app.core.redis import get_redis

logger = get_logger(__name__)

SLOT_ORDER_ID = "order_id"
SLOT_EMAIL = "email"
SLOT_PHONE = "phone"
SLOT_PRODUCT = "product"

SLOT_FIELDS = (SLOT_ORDER_ID, SLOT_EMAIL, SLOT_PHONE, SLOT_PRODUCT)
_SLOT_LABELS = {
    SLOT_ORDER_ID: "订单号",
    SLOT_EMAIL: "邮箱",
    SLOT_PHONE: "手机号",
    SLOT_PRODUCT: "咨询产品",
}

_KEY_PREFIX = "komi:slots:"

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
# 中国大陆手机号（允许 +86 / 空格 / 连字符），前后不能再接数字。
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?86[\s\-]?)?1[3-9]\d{9}(?!\d)")
# "订单号 A1234567" / "order id: 99887766" 这类带标签的写法。
_ORDER_LABELED_RE = re.compile(
    r"(?:订单号|订单编号|订单|单号|运单号|物流单号|order\s*(?:id|no\.?|number)?)"
    r"[\s:：#\-]*([A-Za-z0-9][A-Za-z0-9\-]{5,31})",
    re.IGNORECASE,
)
# 没有标签时只认 "字母前缀 + 长数字"（SF1234567890），避免把产品型号当订单号。
_ORDER_BARE_RE = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2,5}[-_]?\d{6,20})(?![A-Za-z0-9])")
_ORDER_HINTS = ("订单", "单号", "物流", "快递", "发货", "运单", "到货", "order")

# 进程内兜底：{session_id: (expires_at, {slot: value})}
_LOCAL_STORE: Dict[str, tuple] = {}
_LOCAL_LOCK = threading.Lock()


def _ttl() -> int:
    return max(60, settings.CONVERSATION_SLOT_TTL_SECONDS)


def _key(session_id: str) -> str:
    return f"{_KEY_PREFIX}{session_id}"


def _read_local(session_id: str) -> Dict[str, str]:
    now = time.time()
    with _LOCAL_LOCK:
        entry = _LOCAL_STORE.get(session_id)
        if not entry:
            return {}
        expires_at, slots = entry
        if expires_at < now:
            _LOCAL_STORE.pop(session_id, None)
            return {}
        return dict(slots)


def _write_local(session_id: str, slots: Dict[str, str]) -> None:
    with _LOCAL_LOCK:
        _LOCAL_STORE[session_id] = (time.time() + _ttl(), dict(slots))


def get_slots(session_id: Optional[str]) -> Dict[str, str]:
    """Return the slots remembered for ``session_id`` ({} when none)."""
    if not session_id:
        return {}

    client = get_redis()
    if client is not None:
        try:
            data = client.hgetall(_key(session_id))
            # Redis 有数据就直接用；没有则可能是进程内兜底时期写入的。
            if data:
                return {k: v for k, v in data.items() if k in SLOT_FIELDS and v}
        except Exception as e:
            logger.warning(f"Failed to read conversation slots from Redis: {e}")
    return _read_local(session_id)


def _save(session_id: str, slots: Dict[str, str]) -> None:
    client = get_redis()
    if client is not None:
        try:
            key = _key(session_id)
            client.hset(key, mapping=slots)
            client.expire(key, _ttl())
            return
        except Exception as e:
            logger.warning(f"Failed to write conversation slots to Redis: {e}")
    _write_local(session_id, slots)


def update_slots(session_id: Optional[str], updates: Dict[str, Optional[str]]) -> Dict[str, str]:
    """Merge non-empty ``updates`` into the session's slots and return the result."""
    if not session_id or not updates:
        return get_slots(session_id)

    cleaned = {
        key: value.strip()
        for key, value in updates.items()
        if key in SLOT_FIELDS and value and value.strip()
    }
    if not cleaned:
        return get_slots(session_id)

    slots = get_slots(session_id)
    changed = {key: value for key, value in cleaned.items() if slots.get(key) != value}
    if not changed:
        return slots

    slots.update(changed)
    _save(session_id, slots)
    logger.debug(f"Conversation slots updated for session {session_id}: {changed}")
    return slots


def extract_slots(text: str) -> Dict[str, str]:
    """Pull identifier slots out of one visitor message."""
    updates: Dict[str, str] = {}
    if not text:
        return updates

    email = _EMAIL_RE.search(text)
    if email:
        updates[SLOT_EMAIL] = email.group(0)

    phone = _PHONE_RE.search(text)
    if phone:
        updates[SLOT_PHONE] = phone.group(0)

    order = _ORDER_LABELED_RE.search(text)
    if not order and any(hint in text.lower() for hint in _ORDER_HINTS):
        order = _ORDER_BARE_RE.search(text)
    if order:
        updates[SLOT_ORDER_ID] = order.group(1)

    return updates


def update_slots_from_text(session_id: Optional[str], text: str) -> Dict[str, str]:
    """Extract identifier slots from ``text`` and merge them into the session."""
    return update_slots(session_id, extract_slots(text))


def slot_search_terms(session_id: Optional[str]) -> List[str]:
    """Slot values usable as keyword recall terms (exact ids / names)."""
    slots = get_slots(session_id)
    return [slots[field] for field in SLOT_FIELDS if slots.get(field)]


def format_slots_context(slots: Dict[str, str]) -> Optional[str]:
    """Render the slots as a system-prompt block (None when there is nothing)."""
    lines = [
        f"- {_SLOT_LABELS[field]}：{slots[field]}"
        for field in SLOT_FIELDS
        if slots.get(field)
    ]
    if not lines:
        return None

    return (
        "【本会话已知信息（客户在前几轮提供过，不必再问）】\n"
        + "\n".join(lines)
        + "\n使用规则：客户说“这个 / 它 / 我的订单 / 刚才那个”时，指的就是上面的信息；"
        "已经提供过的信息不要再向客户索要，只有客户明确表示更换时才更新。"
    )
