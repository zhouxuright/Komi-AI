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

"""Knowledge search tool with hybrid (vector + keyword) recall.

Why hybrid: the shared embedder is an English sentence model, so a Chinese
question and its Chinese answer score poorly against each other and pure vector
search returns near-random chunks. Chinese also has no word delimiter, so
Postgres full-text search (`to_tsvector('english', …)`) matches nothing either.
The keyword leg therefore does substring matching on CJK 2-grams, and the two
rankings are fused with reciprocal rank fusion (RRF) — no scores to normalise,
no reranker to pay for.
"""

import json
import re
import threading
from typing import Any, Dict, List
from uuid import UUID

from agno.knowledge.agent import AgentKnowledge
from agno.tools import Toolkit
from agno.utils.log import logger
from agno.vectordb.pgvector import PgVector, SearchType
from sqlalchemy import text as sql_text

from app.core.config import settings
from app.database import SessionLocal
from app.knowledge.embedder import get_shared_embedder
from app.repositories.knowledge import KnowledgeRepository
from app.services.conversation_slots import slot_search_terms

# 进程级缓存：同一张向量表只构建一次 PgVector / AgentKnowledge。
# 之前每条消息都会新建 ChatAgent → 新建本工具 → 搜索时再新建 PgVector，
# 而 PgVector 自带 Engine + scoped_session，等于每轮对话都漏一个连接池。
_AGENT_KNOWLEDGE_CACHE: Dict[tuple, AgentKnowledge] = {}
_AGENT_KNOWLEDGE_LOCK = threading.Lock()

# RRF damping constant (the usual 60). Rank 1 in one list adds 1/61.
_RRF_K = 60

# Identifiers come from our own Knowledge rows, never from user input, but the
# table name contains the org uuid (dashes), so validate instead of quoting blindly.
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_\-]+$")

_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]{1,}|[0-9][0-9\-]{5,}")

# Question scaffolding: matching on these says nothing about the answer.
_CJK_STOP_BIGRAMS = {
    "什么", "怎么", "怎样", "如何", "为什", "可以", "是否", "请问", "我的", "我们",
    "你们", "这个", "那个", "一个", "现在", "一下", "麻烦", "谢谢", "是不", "不是",
    "的话", "还是", "就是", "然后", "以及", "如果", "因为", "所以", "知道", "想问",
}


def _get_agent_knowledge(schema: str, table_name: str) -> AgentKnowledge:
    key = (schema, table_name)
    cached = _AGENT_KNOWLEDGE_CACHE.get(key)
    if cached is not None:
        return cached
    with _AGENT_KNOWLEDGE_LOCK:
        cached = _AGENT_KNOWLEDGE_CACHE.get(key)
        if cached is None:
            # 复用全局 Engine，避免为每次检索单独建连接池
            from app.database import engine as shared_engine

            vector_db = PgVector(
                table_name=table_name,
                db_engine=shared_engine,
                schema=schema,
                search_type=SearchType.vector,
                embedder=get_shared_embedder(),
            )
            cached = AgentKnowledge(vector_db=vector_db)
            _AGENT_KNOWLEDGE_CACHE[key] = cached
    return cached


def _quote_identifier(name: str) -> str:
    if not name or not _IDENTIFIER_RE.match(name):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return f'"{name}"'


def _extract_keyword_terms(query: str) -> List[str]:
    """Turn a query into substring terms that work for Chinese and English.

    A CJK run longer than two characters becomes its overlapping 2-grams
    (``退款政策`` -> 退款/款政/政策); Latin words and long digit runs are kept as-is.
    """
    terms: List[str] = []
    seen = set()

    def add(term: str) -> None:
        term = (term or "").strip().lower()
        if len(term) < 2 or term in seen or term in _CJK_STOP_BIGRAMS:
            return
        seen.add(term)
        terms.append(term)

    text = query or ""
    for word in _WORD_RE.findall(text):
        add(word)
    for run in _CJK_RUN_RE.findall(text):
        if len(run) <= 4:
            add(run)
        for index in range(len(run) - 1):
            add(run[index:index + 2])

    return terms


def _keyword_search(
    db,
    schema: str,
    table_name: str,
    terms: List[str],
    filters: Dict[str, Any],
    limit: int,
) -> List[Dict[str, Any]]:
    """Substring recall over one vector table, ranked by how many terms hit.

    Returns rows shaped like vector hits (id/name/content) plus ``hits`` so the
    caller can rank them; ``hits`` is also what makes the "both legs found the
    same chunk" case visible in the logs.
    """
    if not terms:
        return []

    params: Dict[str, Any] = {
        "filters": json.dumps(filters, ensure_ascii=False),
        "limit": limit,
    }
    for index, term in enumerate(terms):
        params[f"t{index}"] = f"%{term}%"

    where_terms = " OR ".join(f"content ILIKE :t{index}" for index in range(len(terms)))
    hit_expr = " + ".join(
        f"CASE WHEN content ILIKE :t{index} THEN 1 ELSE 0 END" for index in range(len(terms))
    )
    statement = sql_text(
        f"SELECT id, name, content, ({hit_expr}) AS hits "
        f"FROM {_quote_identifier(schema)}.{_quote_identifier(table_name)} "
        "WHERE meta_data @> CAST(:filters AS jsonb) "
        f"AND ({where_terms}) "
        "ORDER BY hits DESC, length(content) ASC "
        "LIMIT :limit"
    )

    rows = db.execute(statement, params).fetchall()
    return [
        {
            "id": row.id,
            "name": row.name,
            "content": row.content,
            "hits": int(getattr(row, "hits", 0) or 0),
        }
        for row in rows
    ]


def _fuse(
    vector_docs: List[Any],
    keyword_rows: List[Dict[str, Any]],
    limit: int,
) -> List[Dict[str, Any]]:
    """Reciprocal rank fusion of the two recall lists, best first."""
    scores: Dict[Any, float] = {}
    merged: Dict[Any, Dict[str, Any]] = {}

    for rank, doc in enumerate(vector_docs, start=1):
        key = getattr(doc, "id", None) or getattr(doc, "content", "")[:64]
        scores[key] = scores.get(key, 0.0) + 1.0 / (_RRF_K + rank)
        merged[key] = {
            "id": key,
            "name": getattr(doc, "name", None),
            "content": getattr(doc, "content", None),
            "from_vector": True,
        }

    for rank, row in enumerate(keyword_rows, start=1):
        key = row.get("id")
        scores[key] = scores.get(key, 0.0) + 1.0 / (_RRF_K + rank)
        # A chunk found by both legs keeps its vector record (content is stored
        # the same way) but still counts both ranks in the score.
        merged.setdefault(key, row)

    ordered = sorted(merged.values(), key=lambda item: scores[item["id"]], reverse=True)
    return ordered[:limit]


class KnowledgeSearchByAgent(Toolkit):
    def __init__(
        self,
        agent_id: str,
        org_id: UUID,
        source: str = None,
        session_id: str = None,
        max_results: int = None,
    ):
        super().__init__(name="knowledge_search_by_agent")
        self.name = "knowledge_search_by_agent"
        self.description = "Search the knowledge base for information about a query"
        self.function = self.search_knowledge_base
        self.agent_id = agent_id
        self.org_id = org_id
        self.source = source
        # Used to pull the visitor's known slots (order id / email / phone) into
        # the keyword leg, so "这个到哪了" can still find that order's page.
        self.session_id = session_id
        # Caps how many chunks reach the prompt; set per turn by the context
        # budget (app.services.context_budget.TurnPlan.kb_result_limit).
        self.max_results = max_results
        # Structured citations for the most recent turn: list of {"name", "type"}.
        # Read (and reset) by the chat agent after each run to attach to the response.
        self.collected_sources: List[Dict[str, str]] = []

        # NOTE: this used to export the org's key as OPENAI_API_KEY for agno's
        # old default OpenAI embedder. Search now uses the local FastEmbed
        # embedder and every model gets its key explicitly, so the env write
        # was dead — and a cross-tenant race (concurrent orgs overwrote each
        # other's key in process-global state).
        self.agent_knowledge = None
        self.register(self.search_knowledge_base)

    def _search_terms(self, query: str) -> List[str]:
        """Slot values first (they are exact identifiers), then query terms."""
        terms: List[str] = []
        seen = set()
        for term in [*slot_search_terms(self.session_id), *_extract_keyword_terms(query)]:
            lowered = (term or "").strip().lower()
            if len(lowered) < 2 or lowered in seen:
                continue
            seen.add(lowered)
            terms.append(lowered)
        return terms[: settings.KB_KEYWORD_MAX_TERMS]

    def search_knowledge_base(self, query: str) -> str:
        """Use this function to search the knowledge base for information about a query.

        Args:
            query: The query to search for.
        """
        try:
            logger.debug(f"Searching knowledge base for query: {query}")

            # Use context manager for database operations
            with SessionLocal() as db:
                knowledge_repo = KnowledgeRepository(db)
                # Get knowledge sources linked to this agent
                knowledge_sources = knowledge_repo.get_by_agent(self.agent_id)

                if not knowledge_sources:
                    return "No knowledge sources available for this agent."

                # Initialize agent_knowledge if it doesn't exist
                if self.agent_knowledge is None:
                    # 同一张向量表的所有智能体共用一个 PgVector（连接池 + 会话）
                    source = knowledge_sources[0]
                    self.agent_knowledge = _get_agent_knowledge(
                        schema=source.schema, table_name=source.table_name
                    )
                    logger.debug(
                        f"Vector db reused: {source.schema}.{source.table_name}")

                # Convert UUID to string in filters
                filters = {"agent_id": [str(self.agent_id)]}
                if self.source:
                    filters["name"] = self.source

                terms = self._search_terms(query)

                # Leg 1 — vector recall (semantic, weak for Chinese but free).
                vector_docs: List[Any] = []
                try:
                    vector_docs = self.agent_knowledge.search(
                        query=query,
                        num_documents=settings.KB_VECTOR_TOP_K,
                        filters=filters,
                    )
                except Exception as e:
                    logger.warning(f"Vector recall failed, falling back to keyword only: {e}")

                # Leg 2 — keyword recall per vector table (CJK 2-gram substrings).
                keyword_rows: List[Dict[str, Any]] = []
                tables = {(source.schema, source.table_name) for source in knowledge_sources}
                for schema, table_name in tables:
                    try:
                        keyword_rows.extend(
                            _keyword_search(
                                db, schema, table_name, terms, filters, settings.KB_KEYWORD_TOP_K
                            )
                        )
                    except Exception as e:
                        logger.warning(
                            f"Keyword recall failed on {schema}.{table_name}: {e}"
                        )

                if not vector_docs and not keyword_rows:
                    logger.debug(f"No hits for query (terms={terms})")
                    return "No relevant information found in the knowledge base."

                keyword_rows.sort(key=lambda row: row["hits"], reverse=True)
                result_limit = self.max_results or settings.KB_RESULT_LIMIT
                fused = _fuse(vector_docs, keyword_rows, result_limit)
                logger.debug(
                    f"Recall: vector={len(vector_docs)} keyword={len(keyword_rows)} "
                    f"fused={len(fused)} terms={terms}"
                )

                search_results = []
                for item in fused:
                    content = item.get("content")
                    if not content:
                        continue
                    name = item.get("name") or "Untitled"
                    # Find the source type from knowledge sources
                    source_type = next(
                        (source.source_type.value.lower() for source in knowledge_sources
                         if source.source == name),
                        'unknown'
                    )
                    search_results.append({
                        'content': content,
                        'source_type': source_type,
                        'name': name,
                    })

                if not search_results:
                    return "No relevant information found in the knowledge base."

                # Record structured citations (deduped by name+type) so the chat agent
                # can surface them to the widget.
                seen = {(s['name'], s['type']) for s in self.collected_sources}
                for result in search_results:
                    key = (result['name'], result['source_type'])
                    if key not in seen:
                        seen.add(key)
                        self.collected_sources.append({
                            'name': result['name'],
                            'type': result['source_type'],
                        })

                formatted_results = []
                for result in search_results:
                    formatted_results.append(
                        f"[{result['source_type'].upper()} - {result['name']}] {result['content']}")
                logger.debug(f"Formatted results: {formatted_results}")
                return "\n\n".join(formatted_results)

        except Exception as e:
            logger.error(f"Error searching knowledge base: {str(e)}")
            import traceback
            logger.error(f"Full traceback: {traceback.format_exc()}")
            return "Error searching knowledge base."
