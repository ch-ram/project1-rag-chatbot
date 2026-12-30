
"""
Production RAG chain supporting Ollama and OpenAI.

Features:
- Configurable LLM provider
- FAISS + BM25 hybrid retrieval
- FlashRank reranking through HybridRetriever
- Conversation memory
- Follow-up question condensation
- Asynchronous generation
- Token streaming
- Source citations and retrieval scores
- Per-session concurrency protection
- Session management

Note:
Session memory is stored in process memory.
For multi-instance production deployment, use a shared
session store such as Redis or PostgreSQL.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from src.generation.prompts import (
    get_condense_question_prompt,
    get_rag_prompt,
    get_rag_prompt_with_cot,
)
from src.retrieval.hybrid_retriever import HybridRetriever
from src.utils.config import get_settings
from src.utils.logging import get_logger


logger = get_logger(__name__)


# ==================================================
# Conversation Memory
# ==================================================

class ConversationMemory:
    """Bounded conversation history."""

    def __init__(
        self,
        window_size: int = 10,
    ) -> None:
        if window_size < 1:
            raise ValueError(
                "window_size must be at least 1"
            )

        self.window_size = window_size
        self.messages: list[BaseMessage] = []

    def add_user_message(
        self,
        content: str,
    ) -> None:
        self.messages.append(
            HumanMessage(content=content)
        )
        self._trim()

    def add_ai_message(
        self,
        content: str,
    ) -> None:
        self.messages.append(
            AIMessage(content=content)
        )
        self._trim()

    def add_exchange(
        self,
        question: str,
        answer: str,
    ) -> None:
        self.messages.extend(
            [
                HumanMessage(content=question),
                AIMessage(content=answer),
            ]
        )
        self._trim()

    def get_history(
        self,
    ) -> list[BaseMessage]:
        return self.messages.copy()

    def clear(self) -> None:
        self.messages.clear()

    def _trim(self) -> None:
        limit = self.window_size * 2

        if len(self.messages) > limit:
            self.messages = self.messages[-limit:]


# ==================================================
# RAG Chain
# ==================================================

class RAGChain:
    """
    Retrieval-augmented generation pipeline.

    Flow:
        Question
          -> Follow-up condensation
          -> HybridRetriever
          -> FAISS + BM25
          -> Weighted fusion
          -> FlashRank
          -> Context formatting
          -> LLM generation
          -> Answer + sources
    """

    def __init__(
        self,
        retriever: HybridRetriever,
    ) -> None:
        settings = get_settings()

        self.retriever = retriever

        self.sessions: dict[
            str,
            ConversationMemory,
        ] = {}

        self._session_locks: dict[
            str,
            asyncio.Lock,
        ] = {}

        self._output_parser = StrOutputParser()

        self.memory_window_size = (
            settings.memory_window_size
        )

        provider = settings.llm_provider.lower()

        # ------------------------------------------
        # LLM Provider Selection
        # ------------------------------------------

        if provider == "ollama":
            model_name = settings.ollama_chat_model

            self.llm = ChatOllama(
                model=model_name,
                base_url=settings.ollama_base_url,
                temperature=settings.openai_temperature,
                num_predict=settings.openai_max_tokens,
            )

        elif provider == "openai":
            model_name = settings.openai_model

            if not settings.openai_api_key:
                raise ValueError(
                    "OPENAI_API_KEY is required "
                    "when llm_provider='openai'"
                )

            self.llm = ChatOpenAI(
                model=model_name,
                api_key=settings.openai_api_key,
                temperature=settings.openai_temperature,
                max_tokens=settings.openai_max_tokens,
            )

        else:
            raise ValueError(
                f"Unsupported LLM provider: {provider}. "
                "Supported providers: ollama, openai"
            )

        self.provider = provider
        self.model_name = model_name

        logger.info(
            "generation_provider_initialized",
            provider=provider,
            model=model_name,
        )

    # ==================================================
    # Session Management
    # ==================================================

    def get_or_create_session(
        self,
        session_id: str | None = None,
    ) -> str:
        sid = session_id or str(uuid4())

        if sid not in self.sessions:
            self.sessions[sid] = ConversationMemory(
                window_size=self.memory_window_size
            )

        if sid not in self._session_locks:
            self._session_locks[sid] = asyncio.Lock()

        return sid

    # ==================================================
    # Prepare Question and Retrieve Context
    # ==================================================

    async def _prepare_query(
        self,
        question: str,
        session_id: str | None,
        top_k: int,
    ) -> tuple[
        str,
        ConversationMemory,
        list[tuple[Document, float]],
        str,
    ]:
        sid = self.get_or_create_session(
            session_id
        )

        memory = self.sessions[sid]

        history = memory.get_history()

        effective_question = question

        if history:
            try:
                condensed = (
                    await self._condense_question(
                        question,
                        history,
                    )
                )

                if condensed.strip():
                    effective_question = (
                        condensed.strip()
                    )

            except Exception as exc:
                logger.warning(
                    "question_condensation_failed",
                    error=str(exc),
                    session_id=sid,
                )

        # Run synchronous retrieval off the
        # FastAPI event loop.
        results = await asyncio.to_thread(
            self.retriever.retrieve,
            effective_question,
            top_k=top_k,
        )

        context = self._format_context(
            results
        )

        return sid, memory, results, context

    # ==================================================
    # Asynchronous RAG Query
    # ==================================================

    async def aquery(
        self,
        question: str,
        session_id: str | None = None,
        use_cot: bool = False,
        top_k: int = 5,
    ) -> dict:
        if not question.strip():
            raise ValueError(
                "Question cannot be empty"
            )

        if top_k < 1:
            raise ValueError(
                "top_k must be at least 1"
            )

        sid = self.get_or_create_session(
            session_id
        )

        async with self._session_locks[sid]:
            sid, memory, results, context = (
                await self._prepare_query(
                    question=question,
                    session_id=sid,
                    top_k=top_k,
                )
            )

            prompt = (
                get_rag_prompt_with_cot()
                if use_cot
                else get_rag_prompt()
            )

            chain = (
                prompt
                | self.llm
                | self._output_parser
            )

            try:
                answer = await chain.ainvoke(
                    {
                        "context": context,
                        "question": question,
                        "chat_history": (
                            memory.get_history()
                        ),
                    }
                )

            except Exception as exc:
                logger.error(
                    "rag_generation_failed",
                    session_id=sid,
                    error=str(exc),
                )
                raise

            memory.add_exchange(
                question,
                answer,
            )

            sources = self._build_sources(
                results
            )

            logger.info(
                "rag_query_completed",
                session_id=sid,
                sources=len(sources),
            )

            return {
                "answer": answer,
                "sources": sources,
                "session_id": sid,
                "retrieval_scores": [
                    float(score)
                    for _, score in results
                ],
            }

    # ==================================================
    # Token Streaming
    # ==================================================

    async def astream(
        self,
        question: str,
        session_id: str | None = None,
        use_cot: bool = False,
        top_k: int = 5,
    ) -> AsyncIterator[str]:
        if not question.strip():
            raise ValueError(
                "Question cannot be empty"
            )

        if top_k < 1:
            raise ValueError(
                "top_k must be at least 1"
            )

        sid = self.get_or_create_session(
            session_id
        )

        async with self._session_locks[sid]:
            sid, memory, _results, context = (
                await self._prepare_query(
                    question=question,
                    session_id=sid,
                    top_k=top_k,
                )
            )

            prompt = (
                get_rag_prompt_with_cot()
                if use_cot
                else get_rag_prompt()
            )

            chain = (
                prompt
                | self.llm
                | self._output_parser
            )

            answer_parts: list[str] = []

            try:
                async for token in chain.astream(
                    {
                        "context": context,
                        "question": question,
                        "chat_history": (
                            memory.get_history()
                        ),
                    }
                ):
                    answer_parts.append(token)
                    yield token

            except Exception as exc:
                logger.error(
                    "rag_stream_failed",
                    session_id=sid,
                    error=str(exc),
                )
                raise

            complete_answer = "".join(
                answer_parts
            )

            memory.add_exchange(
                question,
                complete_answer,
            )

            logger.info(
                "rag_stream_completed",
                session_id=sid,
            )

    # ==================================================
    # Source Citations
    # ==================================================

    @staticmethod
    def _build_sources(
        results: list[
            tuple[Document, float]
        ],
    ) -> list[dict]:
        sources = []

        for doc, score in results:
            metadata = doc.metadata

            source_name = (
                metadata.get("file_name")
                or metadata.get("source")
                or "Unknown"
            )

            page = metadata.get(
                "page"
            )

            if page is not None:
                citation = (
                    f"(Page {page}, {source_name})"
                )
            else:
                citation = (
                    f"({source_name})"
                )

            sources.append(
                {
                    "content": (
                        doc.page_content[:300]
                    ),
                    "metadata": metadata,
                    "citation": citation,
                    "score": float(score),
                }
            )

        return sources

    # ==================================================
    # Follow-up Question Condensation
    # ==================================================

    async def _condense_question(
        self,
        question: str,
        chat_history: list[BaseMessage],
    ) -> str:
        prompt = (
            get_condense_question_prompt()
        )

        chain = (
            prompt
            | self.llm
            | self._output_parser
        )

        history_text = "\n".join(
            (
                "Human"
                if isinstance(
                    message,
                    HumanMessage,
                )
                else "AI"
            )
            + f": {message.content}"
            for message in chat_history[-6:]
        )

        return await chain.ainvoke(
            {
                "chat_history": history_text,
                "question": question,
            }
        )

    # ==================================================
    # Context Formatting
    # ==================================================

    @staticmethod
    def _format_context(
        results: list[
            tuple[Document, float]
        ],
    ) -> str:
        if not results:
            return (
                "No relevant documents found."
            )

        parts = []

        for index, (
            doc,
            _score,
        ) in enumerate(
            results,
            start=1,
        ):
            metadata = doc.metadata

            source_name = (
                metadata.get("file_name")
                or metadata.get("source")
                or "Unknown"
            )

            page = metadata.get(
                "page",
                "N/A",
            )

            content = " ".join(
                doc.page_content.split()
            )

            if not content:
                continue

            parts.append(
                f"DOCUMENT {index}\n"
                f"Source: {source_name}\n"
                f"Page: {page}\n\n"
                f"CONTENT:\n{content}"
            )

        return (
            "\n\n".join(parts)
            if parts
            else (
                "No relevant document "
                "content found."
            )
        )

    # ==================================================
    # Clear Session
    # ==================================================

    def clear_session(
        self,
        session_id: str,
    ) -> bool:
        if session_id not in self.sessions:
            return False

        lock = self._session_locks.get(
            session_id
        )

        if lock is not None and lock.locked():
            logger.warning(
                "session_clear_rejected",
                session_id=session_id,
                reason="session_busy",
            )
            return False

        self.sessions[
            session_id
        ].clear()

        del self.sessions[
            session_id
        ]

        self._session_locks.pop(
            session_id,
            None,
        )

        logger.info(
            "session_cleared",
            session_id=session_id,
        )

        return True
