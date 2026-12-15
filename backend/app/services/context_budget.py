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

"""每轮对话的上下文预算裁剪。

固定窗口下，一轮请求的输入由五段构成。这里按比例发额度，超了就按既定顺序裁：

    system 20% / 槽位 5% / 摘要 10% / 最近轮次 40% / 检索片段 25%

裁剪顺序：先砍检索片段，再从最老的轮次整轮丢弃（不低于 2 轮），最后截断摘要。
**槽位和 system 永不裁剪** —— 前者是客户已经说过的关键事实，后者含工具说明与
护栏策略，少一个字都可能改变行为。

token 估算不上 tiktoken：中文 1 字≈1 token，其余 4 字符≈1 token，误差足够小，
而且和实际分词器一样只需要 O(n) 扫描。
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import settings

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

SHARE_SYSTEM = 0.20
SHARE_SLOTS = 0.05
SHARE_SUMMARY = 0.10
SHARE_TURNS = 0.40
SHARE_RETRIEVAL = 0.25

# agno 的 num_history_responses 计的是「轮」，不是消息条数。
MIN_HISTORY_TURNS = 2
MAX_HISTORY_TURNS = 5

# 槽位块再紧也不超过这个长度：它只有几个键值对，超了说明拼接出了问题。
SLOT_HARD_CHARS = 300
# 一个注入的检索片段平均多少 token（~700 字的块，进 prompt 前还会再截）。
AVG_CHUNK_TOKENS = 300

_TRUNCATED_SUFFIX = "…（已按上下文预算截断）"

# 各 provider 的输入窗口（保守取值，仅用于按比例发额度）。真正的上限由
# CONTEXT_WINDOW_MAX_TOKENS 兜住：128k/1M 的模型也不该把 4 万 token 塞进一轮
# 客服对话——费用和首字延迟都不划算。
_MODEL_WINDOW_TOKENS = {
    "OPENAI": 128_000,
    "KOMI_AI": 128_000,
    "ANTHROPIC": 200_000,
    "GOOGLE": 1_000_000,
    "GOOGLEVERTEX": 1_000_000,
    "GROQ": 131_072,
    "DEEPSEEK": 64_000,
    "XAI": 131_072,
    "ZHIPU": 128_000,
    "KIMI": 128_000,
    "MISTRAL": 32_000,
    "HUGGINGFACE": 8_000,
    "OLLAMA": 8_000,
}

# model_type 缺失时按模型名兜底识别。
_MODEL_NAME_MARKERS = (
    ("claude", 200_000),
    ("gemini", 1_000_000),
    ("gpt", 128_000),
    ("deepseek", 64_000),
    ("mistral", 32_000),
    ("llama", 131_072),
    ("qwen", 128_000),
)

DEFAULT_WINDOW_TOKENS = 8_000
MIN_WINDOW_TOKENS = 2_000


def estimate_tokens(text: Optional[str]) -> int:
    """Rough token count: one per CJK character, one per four other chars."""
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    return cjk + (len(text) - cjk) // 4


def _truncate_chars(text: str, limit_chars: int) -> str:
    """Cut at the last sentence boundary, never mid-word."""
    if limit_chars <= 0:
        return ""
    if len(text) <= limit_chars:
        return text

    head = text[:limit_chars]
    for boundary in ("。", "！", "？", "\n"):
        cut = head.rfind(boundary)
        if cut >= limit_chars * 0.5:
            return head[: cut + 1].rstrip() + _TRUNCATED_SUFFIX
    space = head.rfind(" ")
    if space >= limit_chars * 0.7:
        head = head[:space]
    return head.rstrip() + _TRUNCATED_SUFFIX


def resolve_window(
    model_type: Optional[str] = None,
    model_name: Optional[str] = None,
    override: Optional[int] = None,
) -> int:
    """Token window for this turn: explicit override > model lookup > default.

    The auto lookup is clamped by ``CONTEXT_WINDOW_MAX_TOKENS`` (default 16k), so a
    1M-token model still gets a sane per-turn budget.
    """
    forced = settings.CONTEXT_WINDOW_TOKENS if override is None else override
    if forced and forced > 0:
        return forced

    window = _MODEL_WINDOW_TOKENS.get((model_type or "").upper())
    if window is None and model_name:
        lowered = model_name.lower()
        for marker, size in _MODEL_NAME_MARKERS:
            if marker in lowered:
                window = size
                break

    window = window or DEFAULT_WINDOW_TOKENS
    return max(MIN_WINDOW_TOKENS, min(window, settings.CONTEXT_WINDOW_MAX_TOKENS))


@dataclass
class TurnPlan:
    """What the chat agent is allowed to put into this turn's prompt."""

    window: int
    history_turns: int
    kb_result_limit: int
    stats: Dict[str, Any] = field(default_factory=dict)


def fit_turns(
    turn_tokens: List[int],
    budget_tokens: int,
    min_turns: int = MIN_HISTORY_TURNS,
    max_turns: int = MAX_HISTORY_TURNS,
) -> int:
    """Keep the newest messages until ``budget_tokens``; return agno turn count.

    ``turn_tokens`` is ordered oldest -> newest. Without measurements (first turn,
    DB hiccup) fall back to the historical default instead of guessing.
    """
    if not turn_tokens:
        return max_turns

    kept = 0
    used = 0
    for tokens in reversed(turn_tokens):
        # Always keep the minimum window, even if it overflows a little.
        if kept >= min_turns * 2 and used + tokens > budget_tokens:
            break
        used += tokens
        kept += 1

    return max(min_turns, min(max_turns, kept // 2 or min_turns))


def kb_result_limit(
    budget_tokens: int,
    max_results: Optional[int] = None,
) -> int:
    """How many knowledge chunks fit in the retrieval share."""
    ceiling = max_results or settings.KB_RESULT_LIMIT
    return max(1, min(ceiling, budget_tokens // AVG_CHUNK_TOKENS or 1))


def plan_agent_context(
    system_text: str,
    history_turn_tokens: Optional[List[int]] = None,
    window: Optional[int] = None,
    model_type: Optional[str] = None,
    model_name: Optional[str] = None,
) -> TurnPlan:
    """Budget for the parts ChatAgent controls: history depth and retrieval size."""
    window = window or resolve_window(model_type, model_name)
    system_tokens = estimate_tokens(system_text)
    turns_budget = int(window * SHARE_TURNS)
    retrieval_budget = int(window * SHARE_RETRIEVAL)

    history_turns = fit_turns(history_turn_tokens or [], turns_budget)
    kb_limit = kb_result_limit(retrieval_budget)

    stats: Dict[str, Any] = {
        "window": window,
        "system_tokens": system_tokens,
        "turns_budget": turns_budget,
        "history_turns": history_turns,
        "retrieval_budget": retrieval_budget,
        "kb_result_limit": kb_limit,
    }
    if system_tokens > window * SHARE_SYSTEM:
        # System prompts are never trimmed (tools + guardrails live there); flag
        # it so prompt growth is visible in the logs instead of silently eating
        # the history budget.
        stats["system_over_budget"] = True
        stats["system_share"] = round(system_tokens / window, 3)

    return TurnPlan(
        window=window,
        history_turns=history_turns,
        kb_result_limit=kb_limit,
        stats=stats,
    )


def fit_extra_parts(
    slot_context: Optional[str],
    summary_context: Optional[str],
    window: Optional[int] = None,
    model_type: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """Trim the summary/slots block to its share and join it for ``extra_context``.

    Slots are protected (they are facts the customer already gave us); only the
    summary is truncated, and only once it exceeds its 10% share.
    """
    window = window or resolve_window(model_type, model_name)
    slot_budget = int(window * SHARE_SLOTS)
    summary_budget = int(window * SHARE_SUMMARY)

    slots = (slot_context or "").strip()
    slot_char_cap = max(1, min(slot_budget, SLOT_HARD_CHARS))
    if len(slots) > slot_char_cap:
        slots = _truncate_chars(slots, slot_char_cap)

    summary = (summary_context or "").strip()
    summary_trimmed = False
    if summary and estimate_tokens(summary) > summary_budget:
        summary = _truncate_chars(summary, summary_budget)
        summary_trimmed = True

    extra = "\n\n".join(part for part in (summary, slots) if part) or None
    stats: Dict[str, Any] = {
        "window": window,
        "summary_tokens": estimate_tokens(summary),
        "slot_tokens": estimate_tokens(slots),
        "summary_trimmed": summary_trimmed,
    }
    return extra, stats
