
"""
Production embedding generation and FAISS index management.

Features:
- Ollama and OpenAI embedding providers
- FAISS cosine similarity search
- Flat and IVF vector indexes
- Batch embedding generation
- Incremental document uploads
- Persistent vector indexes
- Embedding model compatibility checks
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

from src.utils.config import get_settings
from src.utils.logging import get_logger


logger = get_logger(__name__)


class EmbeddingManager:
    """Manage document embeddings and FAISS vector indexes."""

    def __init__(self):
        settings = get_settings()

        self.index_path = Path(settings.faiss_index_path)
        self.provider = settings.llm_provider.lower()

        if self.provider == "ollama":
            self.model_name = settings.ollama_embedding_model
            self.dimension = settings.ollama_embedding_dimensions

            self.embeddings = OllamaEmbeddings(
                model=self.model_name,
                base_url=settings.ollama_base_url,
            )

        elif self.provider == "openai":
            self.model_name = settings.openai_embedding_model
            self.dimension = settings.openai_embedding_dimensions

            self.embeddings = OpenAIEmbeddings(
                model=self.model_name,
                dimensions=self.dimension,
            )

        else:
            raise ValueError(
                f"Unsupported embedding provider: {self.provider}"
            )

        self.index: faiss.Index | None = None
        self.documents: list[Document] = []

        logger.info(
            "embedding_provider_initialized",
            provider=self.provider,
            model=self.model_name,
            dimension=self.dimension,
        )

    # ==================================================
    # Validate Embeddings
    # ==================================================

    def _prepare_vectors(
        self,
        embeddings: list[list[float]],
    ) -> np.ndarray:

        vectors = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if vectors.ndim != 2:
            raise ValueError(
                "Embeddings must be a two-dimensional array."
            )

        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch. "
                f"Expected {self.dimension}, "
                f"received {vectors.shape[1]}."
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "Embedding vectors contain NaN or infinity."
            )

        norms = np.linalg.norm(vectors, axis=1)

        if np.any(norms == 0):
            raise ValueError(
                "Embedding vectors cannot have zero magnitude."
            )

        vectors = np.ascontiguousarray(vectors)

        faiss.normalize_L2(vectors)

        return vectors

    # ==================================================
    # Create Index
    # ==================================================

    def create_index(
        self,
        documents: list[Document],
    ) -> faiss.Index:

        if not documents:
            raise ValueError(
                "Cannot create an index with zero documents."
            )

        logger.info(
            "creating_embeddings",
            total=len(documents),
        )

        texts = [
            doc.page_content
            for doc in documents
        ]

        vectors = self._batch_embed(texts)

        vectors_np = self._prepare_vectors(vectors)

        vector_count = len(vectors_np)

        if vector_count < 1000:
            new_index = faiss.IndexFlatIP(
                self.dimension
            )

        else:
            settings = get_settings()

            nlist = min(
                settings.faiss_nlist,
                max(1, vector_count // 10),
            )

            quantizer = faiss.IndexFlatIP(
                self.dimension
            )

            new_index = faiss.IndexIVFFlat(
                quantizer,
                self.dimension,
                nlist,
                faiss.METRIC_INNER_PRODUCT,
            )

            new_index.train(vectors_np)

            new_index.nprobe = max(
                1,
                min(settings.faiss_nprobe, nlist),
            )

        new_index.add(vectors_np)

        self.index = new_index
        self.documents = list(documents)

        logger.info(
            "index_created",
            vectors=vector_count,
            dimension=self.dimension,
        )

        return self.index

    # ==================================================
    # Add Documents
    # ==================================================

    def add_documents(
        self,
        documents: list[Document],
    ) -> int:

        if not documents:
            logger.warning("no_documents_to_add")
            return 0

        if self.index is not None:
            self._validate_index()

        logger.info(
            "adding_documents",
            count=len(documents),
        )

        texts = [
            doc.page_content
            for doc in documents
        ]

        vectors = self._batch_embed(texts)

        vectors_np = self._prepare_vectors(vectors)

        if self.index is None:
            logger.info("creating_new_index")

            self.index = faiss.IndexFlatIP(
                self.dimension
            )

        self.index.add(vectors_np)

        self.documents.extend(documents)

        logger.info(
            "documents_added",
            added_count=len(documents),
            total_documents=len(self.documents),
            total_vectors=self.index.ntotal,
        )

        return len(documents)

    # ==================================================
    # Semantic Search
    # ==================================================

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[tuple[Document, float]]:

        if self.index is None or self.index.ntotal == 0:
            logger.warning("empty_index_search")
            return []

        if top_k <= 0:
            return []

        self._validate_index()

        query_embedding = self.embeddings.embed_query(
            query
        )

        query_vector = self._prepare_vectors(
            [query_embedding]
        )

        scores, indices = self.index.search(
            query_vector,
            min(top_k, self.index.ntotal),
        )

        results = []

        for score, idx in zip(
            scores[0],
            indices[0],
            strict=False,
        ):
            if idx < 0:
                continue

            results.append(
                (
                    self.documents[int(idx)],
                    float(score),
                )
            )

        logger.info(
            "search_complete",
            query=query[:50],
            results=len(results),
        )

        return results

    # ==================================================
    # Validate Index
    # ==================================================

    def _validate_index(self) -> None:

        if self.index is None:
            return

        if self.index.d != self.dimension:
            raise ValueError(
                f"FAISS dimension mismatch. "
                f"Index dimension: {self.index.d}, "
                f"embedding dimension: {self.dimension}."
            )

        if self.index.ntotal != len(self.documents):
            raise ValueError(
                "FAISS index and document count mismatch. "
                f"Vectors: {self.index.ntotal}, "
                f"documents: {len(self.documents)}."
            )

    # ==================================================
    # Save Index
    # ==================================================

    def save(self) -> None:

        if self.index is None:
            raise ValueError("No index to save.")

        self._validate_index()

        self.index_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        faiss.write_index(
            self.index,
            str(self.index_path / "index.faiss"),
        )

        docs_data = [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
            }
            for doc in self.documents
        ]

        with open(
            self.index_path / "documents.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                docs_data,
                file,
                indent=2,
                ensure_ascii=False,
                default=str,
            )

        manifest = {
            "provider": self.provider,
            "model": self.model_name,
            "dimension": self.dimension,
            "vector_count": int(self.index.ntotal),
        }

        with open(
            self.index_path / "manifest.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                manifest,
                file,
                indent=2,
            )

        logger.info(
            "index_saved",
            path=str(self.index_path),
        )

    # ==================================================
    # Load Index
    # ==================================================

    def load(self) -> bool:

        index_file = self.index_path / "index.faiss"
        docs_file = self.index_path / "documents.json"
        manifest_file = self.index_path / "manifest.json"

        if not index_file.exists() or not docs_file.exists():
            logger.warning(
                "no_saved_index",
                path=str(self.index_path),
            )
            return False

        if not manifest_file.exists():
            raise ValueError(
                "Saved index has no embedding manifest. "
                "Back up the existing index and rebuild "
                "using the configured embedding model."
            )

        with open(
            manifest_file,
            encoding="utf-8",
        ) as file:
            manifest = json.load(file)

        if (
            manifest.get("provider") != self.provider
            or manifest.get("model") != self.model_name
            or manifest.get("dimension") != self.dimension
        ):
            raise ValueError(
                "Saved FAISS index uses a different "
                "embedding provider, model, or dimension. "
                "Rebuild the index."
            )

        loaded_index = faiss.read_index(
            str(index_file)
        )

        with open(
            docs_file,
            encoding="utf-8",
        ) as file:
            docs_data = json.load(file)

        loaded_documents = [
            Document(
                page_content=item["content"],
                metadata=item.get("metadata", {}),
            )
            for item in docs_data
        ]

        if loaded_index.d != self.dimension:
            raise ValueError(
                "Loaded FAISS index dimension mismatch."
            )

        if loaded_index.ntotal != len(loaded_documents):
            raise ValueError(
                "Loaded index and document count mismatch."
            )

        if loaded_index.ntotal != manifest.get("vector_count"):
            raise ValueError(
                "Saved index manifest vector count mismatch."
            )

        if isinstance(loaded_index, faiss.IndexIVFFlat):
            settings = get_settings()

            loaded_index.nprobe = max(
                1,
                min(
                    settings.faiss_nprobe,
                    loaded_index.nlist,
                ),
            )

        self.index = loaded_index
        self.documents = loaded_documents

        logger.info(
            "index_loaded",
            vectors=self.index.ntotal,
            documents=len(self.documents),
        )

        return True

    # ==================================================
    # Batch Embedding
    # ==================================================

    def _batch_embed(
        self,
        texts: list[str],
        batch_size: int = 100,
    ) -> list[list[float]]:

        if batch_size <= 0:
            raise ValueError(
                "Batch size must be greater than zero."
            )

        all_embeddings = []

        for i in range(
            0,
            len(texts),
            batch_size,
        ):
            batch = texts[i:i + batch_size]

            embeddings = self.embeddings.embed_documents(
                batch
            )

            all_embeddings.extend(embeddings)

            logger.debug(
                "embedding_batch",
                progress=(
                    f"{min(i + batch_size, len(texts))}"
                    f"/{len(texts)}"
                ),
            )

        return all_embeddings
