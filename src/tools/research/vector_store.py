"""ChromaDB vector store with local HuggingFace all-MiniLM-L6-v2 embeddings."""

from pathlib import Path
from typing import Any

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.types import EmbeddingFunction
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _sanitize_metadata_value(value: Any) -> str | int | float | bool:
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class ResearchVectorStore:
    """Manages chunking, local embedding, and semantic retrieval in ChromaDB."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        collection_name: str = "research_chunks",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        client: ClientAPI | None = None,
        embedding_function: EmbeddingFunction | None = None,
    ) -> None:
        self.persist_dir: Path | None = Path(persist_dir) if persist_dir is not None else None
        self.embedding_model = embedding_model

        if client is not None:
            self._client = client
        else:
            if self.persist_dir is None:
                raise ValueError("persist_dir is required when client is not provided.")
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))

        self._embedding_fn = (
            embedding_function
            if embedding_function is not None
            else SentenceTransformerEmbeddingFunction(model_name=embedding_model)
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._embedding_fn,
        )
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def add_document(
        self,
        content: str,
        source_id: str,
        source_url: str,
        title: str,
        research_question: str,
    ) -> int:
        """Split content into chunks and upsert them with source metadata."""
        text = (content or "").strip()
        if not text:
            return 0

        chunks = self._splitter.split_text(text)
        if not chunks:
            return 0

        ids = [f"{source_id}_chunk_{i}" for i in range(len(chunks))]
        metadata = {
            "source_id": _sanitize_metadata_value(source_id),
            "source_url": _sanitize_metadata_value(source_url),
            "title": _sanitize_metadata_value(title or source_url),
            "research_question": _sanitize_metadata_value(research_question),
        }
        metadatas = [dict(metadata) for _ in chunks]

        self._collection.upsert(
            ids=ids,
            documents=chunks,
            metadatas=metadatas,
        )
        return len(chunks)

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top-k semantically similar chunks for a query."""
        total = self._collection.count()
        if total == 0:
            return []

        n_results = min(max(k, 1), total)
        kwargs: dict[str, Any] = {
            "query_texts": [query],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        chunks: list[dict[str, Any]] = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            chunks.append(
                {
                    "content": doc,
                    "metadata": meta or {},
                    "distance": float(dist) if dist is not None else 0.0,
                }
            )
        return chunks

    def count(self) -> int:
        """Return total number of stored chunks."""
        return self._collection.count()
