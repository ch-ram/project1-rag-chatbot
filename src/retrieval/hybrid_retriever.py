
"""
Production hybrid retrieval for RAG.

Features:
- Dense semantic search using FAISS
- Sparse keyword search using BM25
- Weighted Reciprocal Rank Fusion (RRF)
- Optional FlashRank cross-encoder reranking
- OCR-friendly tokenization
- Automatic BM25 refresh after document ingestion
- Ollama and OpenAI embedding compatibility
"""

from __future__ import annotations

import hashlib
import re
from enum import StrEnum

import numpy as np
from langchain_core.documents import Document

from src.ingestion.embeddings import EmbeddingManager
from src.utils.config import get_settings
from src.utils.logging import get_logger


logger = get_logger(__name__)


class RetrievalStrategy(StrEnum):
    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"


# ==================================================
# Document Identity
# ==================================================

def document_id(document: Document) -> str:
    """
    Generate a stable document identity.

    Prefer a supplied content hash.
    Otherwise derive an identity from text and metadata.
    """

    content_hash = document.metadata.get("content_hash")

    if content_hash:
        return str(content_hash)

    payload = (
        document.page_content
        + "\n"
        + repr(sorted(
            (str(key), str(value))
            for key, value in document.metadata.items()
        ))
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def tokenize(text: str) -> list[str]:
    """
    Tokenize text for BM25.

    Supports punctuation-heavy and OCR-derived content.
    """

    return re.findall(
        r"\w+",
        text.casefold(),
        flags=re.UNICODE,
    )


# ==================================================
# BM25 Retriever
# ==================================================

class BM25Retriever:
    """Sparse keyword retrieval over indexed documents."""

    def __init__(
        self,
        documents: list[Document],
    ):
        from rank_bm25 import BM25Okapi

        self.documents = list(documents)

        tokenized = [
            tokenize(doc.page_content)
            for doc in self.documents
        ]

        self.bm25 = (
            BM25Okapi(tokenized)
            if tokenized
            else None
        )

        logger.info(
            "bm25_initialized",
            doc_count=len(self.documents),
        )

    def search(
        self,
        query: str,
        top_k: int = 20,
    ) -> list[tuple[Document, float]]:

        if (
            self.bm25 is None
            or not query.strip()
            or top_k <= 0
        ):
            return []

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = np.argsort(scores)[::-1]

        results: list[tuple[Document, float]] = []

        for idx in ranked_indices:
            score = float(scores[idx])

            if not np.isfinite(score) or score <= 0:
                continue

            results.append(
                (self.documents[int(idx)], score)
            )

            if len(results) >= top_k:
                break

        return results


# ==================================================
# FlashRank Reranker
# ==================================================

class CrossEncoderReranker:
    """Optional local FlashRank reranking."""

    def __init__(
        self,
        model_name: str = "ms-marco-MiniLM-L-12-v2",
    ):
        self.enabled = False
        self.ranker = None

        try:
            from flashrank import Ranker

            self.ranker = Ranker(
                model_name=model_name
            )

            self.enabled = True

            logger.info(
                "reranker_initialized",
                backend="flashrank",
                model=model_name,
            )

        except (ImportError, OSError, ValueError) as exc:
            logger.warning(
                "reranker_disabled",
                reason=str(exc),
            )

    def rerank(
        self,
        query: str,
        documents: list[tuple[Document, float]],
        top_k: int = 10,
    ) -> list[tuple[Document, float]]:

        if top_k <= 0:
            return []

        if not documents:
            return []

        if not self.enabled or self.ranker is None:
            return documents[:top_k]

        from flashrank import RerankRequest

        passages = [
            {
                "id": str(i),
                "text": doc.page_content,
                "meta": doc.metadata,
            }
            for i, (doc, _) in enumerate(documents)
        ]

        request = RerankRequest(
            query=query,
            passages=passages,
        )

        try:
            ranked_results = self.ranker.rerank(
                request
            )

            reranked = []

            for result in ranked_results[:top_k]:
                idx = int(result["id"])

                reranked.append(
                    (
                        documents[idx][0],
                        float(result["score"]),
                    )
                )

            return reranked

        except Exception as exc:
            logger.warning(
                "reranking_failed",
                error=str(exc),
            )

            return documents[:top_k]


# ==================================================
# Hybrid Retriever
# ==================================================

class HybridRetriever:
    """
    Combine dense and sparse retrieval.

    Dense:
        Ollama/OpenAI embeddings + FAISS

    Sparse:
        BM25 keyword retrieval

    Fusion:
        Weighted reciprocal rank fusion

    Reranking:
        Optional FlashRank cross-encoder
    """

    def __init__(
        self,
        embedding_manager: EmbeddingManager,
        strategy: str | None = None,
    ):
        settings = get_settings()

        self.embedding_manager = embedding_manager

        self.strategy = RetrievalStrategy(
            strategy or settings.retrieval_strategy
        )

        # Favor keywords for OCR-heavy documents.
        self.bm25_weight = 0.7
        self.dense_weight = 0.3

        self.top_k = settings.retrieval_top_k

        self.reranker = CrossEncoderReranker()

        self.bm25: BM25Retriever | None = None

        self._bm25_document_count = -1
        self._bm25_documents_ref = None

        self.refresh()

        logger.info(
            "hybrid_retriever_initialized",
            strategy=self.strategy,
            top_k=self.top_k,
            bm25_weight=self.bm25_weight,
            dense_weight=self.dense_weight,
        )

    # ==================================================
    # Refresh BM25
    # ==================================================

    def refresh(self) -> None:
        """
        Rebuild BM25 from the current embedding documents.

        Call this after document ingestion if documents
        are modified in place.
        """

        documents = self.embedding_manager.documents

        if not documents:
            self.bm25 = None
        else:
            self.bm25 = BM25Retriever(documents)

        self._bm25_document_count = len(documents)
        self._bm25_documents_ref = documents

        logger.info(
            "bm25_refreshed",
            documents=len(documents),
        )

    def _ensure_bm25_current(self) -> None:
        documents = self.embedding_manager.documents

        if (
            self._bm25_document_count != len(documents)
            or self._bm25_documents_ref is not documents
        ):
            self.refresh()

    # ==================================================
    # Retrieve
    # ==================================================

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        strategy: str | None = None,
    ) -> list[tuple[Document, float]]:

        k = self.top_k if top_k is None else top_k

        if k <= 0 or not query.strip():
            return []

        selected_strategy = (
            RetrievalStrategy(strategy)
            if strategy
            else self.strategy
        )

        self._ensure_bm25_current()

        logger.info(
            "retrieving",
            query=query[:100],
            strategy=selected_strategy,
            top_k=k,
        )

        candidate_count = k * 4

        if selected_strategy == RetrievalStrategy.DENSE:
            results = self._dense_search(
                query,
                candidate_count,
            )

        elif selected_strategy == RetrievalStrategy.SPARSE:
            results = self._sparse_search(
                query,
                candidate_count,
            )

        else:
            results = self._hybrid_search(
                query,
                candidate_count,
            )

        results = self.reranker.rerank(
            query,
            results,
            top_k=k,
        )

        logger.info(
            "retrieval_complete",
            strategy=selected_strategy,
            results=len(results),
        )

        return results

    # ==================================================
    # Dense Search
    # ==================================================

    def _dense_search(
        self,
        query: str,
        top_k: int,
    ) -> list[tuple[Document, float]]:

        return self.embedding_manager.search(
            query,
            top_k=top_k,
        )

    # ==================================================
    # Sparse Search
    # ==================================================

    def _sparse_search(
        self,
        query: str,
        top_k: int,
    ) -> list[tuple[Document, float]]:

        self._ensure_bm25_current()

        if self.bm25 is None:
            return []

        return self.bm25.search(
            query,
            top_k=top_k,
        )

    # ==================================================
    # Hybrid Search
    # ==================================================

    def _hybrid_search(
        self,
        query: str,
        top_k: int,
    ) -> list[tuple[Document, float]]:

        dense_results = self._dense_search(
            query,
            top_k,
        )

        sparse_results = self._sparse_search(
            query,
            top_k,
        )

        return self._weighted_fusion(
            dense_results,
            sparse_results,
            top_k=top_k,
        )

    # ==================================================
    # Weighted Reciprocal Rank Fusion
    # ==================================================

    def _weighted_fusion(
        self,
        dense_results: list[tuple[Document, float]],
        sparse_results: list[tuple[Document, float]],
        top_k: int = 20,
    ) -> list[tuple[Document, float]]:
        """
        Weighted RRF.

        Avoids combining incompatible raw similarity scores.
        """

        if top_k <= 0:
            return []

        rrf_k = 60

        scores: dict[str, float] = {}
        documents: dict[str, Document] = {}

        sources = (
            (dense_results, self.dense_weight),
            (sparse_results, self.bm25_weight),
        )

        for results, weight in sources:
            seen: set[str] = set()

            for rank, (doc, _) in enumerate(
                results,
                start=1,
            ):
                doc_key = document_id(doc)

                if doc_key in seen:
                    continue

                seen.add(doc_key)
                documents[doc_key] = doc

                scores[doc_key] = (
                    scores.get(doc_key, 0.0)
                    + weight / (rrf_k + rank)
                )

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        return [
            (documents[doc_key], float(score))
            for doc_key, score in ranked[:top_k]
        ]

    # ==================================================
    # Standard Reciprocal Rank Fusion
    # ==================================================

    @staticmethod
    def _reciprocal_rank_fusion(
        dense_results: list[tuple[Document, float]],
        sparse_results: list[tuple[Document, float]],
        top_k: int = 20,
        k: int = 60,
    ) -> list[tuple[Document, float]]:
        """Fuse ranked results using standard RRF."""

        if k <= 0:
            raise ValueError("k must be positive")

        if top_k <= 0:
            return []

        scores: dict[str, float] = {}
        documents: dict[str, Document] = {}

        for results in (dense_results, sparse_results):
            seen: set[str] = set()

            for rank, (doc, _) in enumerate(
                results,
                start=1,
            ):
                doc_key = document_id(doc)

                if doc_key in seen:
                    continue

                seen.add(doc_key)
                documents[doc_key] = doc

                scores[doc_key] = (
                    scores.get(doc_key, 0.0)
                    + 1.0 / (k + rank)
                )

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        return [
            (documents[doc_key], float(score))
            for doc_key, score in ranked[:top_k]
        ]
