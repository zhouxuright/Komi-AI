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

from typing import List, Dict, Any
import threading
from agno.tools import Toolkit
from agno.utils.log import logger
from app.database import SessionLocal
from app.repositories.knowledge_to_agent import KnowledgeToAgentRepository
from app.repositories.knowledge import KnowledgeRepository
from agno.knowledge.agent import AgentKnowledge
from agno.vectordb.pgvector import PgVector, SearchType
from app.knowledge.embedder import get_shared_embedder
from uuid import UUID

# 进程级缓存：同一张向量表只构建一次 PgVector / AgentKnowledge。
# 之前每条消息都会新建 ChatAgent → 新建本工具 → 搜索时再新建 PgVector，
# 而 PgVector 自带 Engine + scoped_session，等于每轮对话都漏一个连接池。
_AGENT_KNOWLEDGE_CACHE: Dict[tuple, AgentKnowledge] = {}
_AGENT_KNOWLEDGE_LOCK = threading.Lock()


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


class KnowledgeSearchByAgent(Toolkit):
    def __init__(self, agent_id: str, org_id: UUID, source: str = None):
        super().__init__(name="knowledge_search_by_agent")
        self.name = "knowledge_search_by_agent"
        self.description = "Search the knowledge base for information about a query"
        self.function = self.search_knowledge_base
        self.agent_id = agent_id
        self.org_id = org_id
        self.source = source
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
                logger.debug(f"Search filters: {filters}")

                # Search with filters - reduced from 5 to 3 documents for faster retrieval
                # Only retrieve what we actually use to minimize database query time
                documents = self.agent_knowledge.search(
                    query=query,
                    num_documents=3,  # Reduced from 5 to 3 since we only use top 3 anyway
                    filters=filters
                )
                logger.debug(f"Documents: {documents}")

                search_results = []
                for doc in documents:
                    if doc.content:
                        # Find the source type from knowledge sources
                        source_type = next(
                            (source.source_type.value.lower() for source in knowledge_sources if source.source == doc.name),
                            'unknown'
                        )
                        search_results.append({
                            'content': doc.content,
                            'source_type': source_type,
                            'name': doc.name or 'Untitled',
                            'similarity': doc.score if hasattr(doc, 'score') else 0.0
                        })

                if not search_results:
                    return "No relevant information found in the knowledge base."

                # Sort by similarity and format results
                search_results.sort(key=lambda x: x['similarity'], reverse=True)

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

                # Return all results (already limited to 3)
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
