"""Unit and integration tests for the TITAN research tool."""

import asyncio
import hashlib
import json
import logging
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from titan.tools.registry import build_tools
from titan.tools.research import (
    ResearchConfig,
    ResearchVectorStore,
    SearchResult,
    build_research_tools,
    decompose_problem,
    make_source_id,
    run_research,
)
from titan.tools.research.search import _normalize_extract_results, _normalize_search_results


class HashEmbeddingFunction(EmbeddingFunction[Documents]):
    """Deterministic offline embedding function for unit tests."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        vectors: Embeddings = []
        for text in input:
            vec = [0.0] * self.dim
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "big") % self.dim
                vec[idx] += 1.0
            norm = sum(v * v for v in vec) ** 0.5
            if norm > 0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors


class FakeSearchClient:
    """Fake TavilyClient that records queries and supports simulated failures."""

    def __init__(
        self,
        results_by_query: dict[str, list[SearchResult]],
        extracted_by_url: dict[str, str] | None = None,
        fail_queries: set[str] | None = None,
    ) -> None:
        self.results_by_query = results_by_query
        self.extracted_by_url = extracted_by_url or {}
        self.fail_queries = fail_queries or set()
        self.searched_queries: list[str] = []
        self.extracted_urls: list[str] = []

    def search(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        self.searched_queries.append(query)
        if query in self.fail_queries:
            raise RuntimeError(f"Simulated Tavily failure for {query}")
        results = self.results_by_query.get(query, [])
        if max_results is not None:
            return results[: max(1, max_results)]
        return results

    def extract(self, urls: list[str]) -> dict[str, str]:
        self.extracted_urls.extend(urls)
        return {u: self.extracted_by_url[u] for u in urls if u in self.extracted_by_url}


def make_test_store(collection_name: str) -> ResearchVectorStore:
    client = chromadb.EphemeralClient()
    return ResearchVectorStore(
        client=client,
        collection_name=collection_name,
        embedding_function=HashEmbeddingFunction(),
        chunk_size=120,
        chunk_overlap=20,
    )


def test_source_id() -> None:
    url_a = "https://example.com/a"
    url_b = "https://example.com/b"
    id_a1 = make_source_id(url_a)
    id_a2 = make_source_id(url_a)
    id_b = make_source_id(url_b)

    assert id_a1.startswith("src_")
    assert id_a1 == id_a2
    assert id_a1 != id_b


def test_normalize_tavily_responses() -> None:
    raw_search = {
        "results": [
            {"url": "https://example.com/1", "title": "Doc 1", "content": "Hello", "score": 0.9},
            {"url": "", "title": "Missing URL", "content": "Skip"},
            "invalid-item",
        ]
    }
    normalized = _normalize_search_results(raw_search)
    assert len(normalized) == 1
    assert normalized[0].url == "https://example.com/1"
    assert normalized[0].score == 0.9
    assert _normalize_search_results("unexpected") == []

    raw_extract = {
        "results": [
            {"url": "https://example.com/1", "raw_content": "Full page text"},
            {"url": "https://example.com/2", "content": "Fallback content"},
            {"url": "https://example.com/3", "raw_content": "   "},
        ]
    }
    extracted = _normalize_extract_results(raw_extract)
    assert extracted == {
        "https://example.com/1": "Full page text",
        "https://example.com/2": "Fallback content",
    }


def test_vector_store() -> None:
    store = make_test_store("test_vector_store")
    assert store.count() == 0
    assert store.similarity_search("python queue", k=3) == []

    assert store.add_document("   ", "src_empty", "https://e", "Empty", "q") == 0

    added = store.add_document(
        content="Celery supports distributed task queues with Redis or RabbitMQ brokers.",
        source_id="src_celery",
        source_url="https://docs.celeryq.dev",
        title="Celery Docs",
        research_question="Python task queue options",
    )
    assert added >= 1
    first_count = store.count()

    # Re-upserting the same source_id must be idempotent.
    added_again = store.add_document(
        content="Celery supports distributed task queues with Redis or RabbitMQ brokers.",
        source_id="src_celery",
        source_url="https://docs.celeryq.dev",
        title="Celery Docs",
        research_question="Python task queue options",
    )
    assert added_again == added
    assert store.count() == first_count

    store.add_document(
        content="SQLite provides an embedded relational database stored in a single local file.",
        source_id="src_sqlite",
        source_url="https://sqlite.org",
        title="SQLite Docs",
        research_question="Local database options",
    )

    hits = store.similarity_search("Celery Redis broker task queue", k=1)
    assert len(hits) == 1
    assert hits[0]["metadata"]["source_id"] == "src_celery"
    assert hits[0]["metadata"]["source_url"] == "https://docs.celeryq.dev"

    filtered = store.similarity_search(
        "database or queue",
        k=2,
        where={"source_id": "src_sqlite"},
    )
    assert len(filtered) == 1
    assert filtered[0]["metadata"]["source_id"] == "src_sqlite"


async def test_decompose_problem() -> None:
    cfg = ResearchConfig(max_sub_problems=3)

    # JSON array with duplicate and excess item.
    def json_llm(_prompt: str) -> str:
        return json.dumps(
            [
                "What brokers do Python task queues require?",
                "what brokers do python task queues require?",
                "How do retry semantics compare?",
                "Which library has simpler local setup?",
                "Should be capped out",
            ]
        )

    sub = await decompose_problem("Pick a Python task queue", json_llm, cfg)
    assert sub == [
        "What brokers do Python task queues require?",
        "How do retry semantics compare?",
        "Which library has simpler local setup?",
    ]

    # Numbered / bulleted list fallback.
    async def list_llm(_prompt: str) -> str:
        return "1. First sub-problem\n- Second sub-problem\n* Third sub-problem"

    sub2 = await decompose_problem("Pick a cache", list_llm, cfg)
    assert sub2 == ["First sub-problem", "Second sub-problem", "Third sub-problem"]

    # Empty / failing LLM falls back to original problem.
    def bad_llm(_prompt: str) -> str:
        return "   "

    assert await decompose_problem("Fallback problem", bad_llm, cfg) == ["Fallback problem"]


async def test_run_research_pipeline() -> None:
    store = make_test_store("test_pipeline")
    cfg = ResearchConfig(
        max_sub_problems=3,
        max_search_results=2,
        max_extract_urls=1,
        top_k_per_query=2,
        min_content_chars_for_skip_extract=50,
    )

    sub_q1 = "Compare SQLite vs Postgres for single-user CLI"
    sub_q2 = "Concurrency limits of SQLite WAL mode"
    sub_q3 = "Simulated failing sub-problem"

    search_client = FakeSearchClient(
        results_by_query={
            sub_q1: [
                SearchResult(
                    url="https://example.com/sqlite-cli",
                    title="SQLite for CLIs",
                    content="Thin snippet",  # triggers extract
                    score=0.95,
                ),
            ],
            sub_q2: [
                SearchResult(
                    url="https://example.com/wal",
                    title="SQLite WAL",
                    content=(
                        "SQLite WAL mode allows concurrent readers with a single writer "
                        "and performs well for local CLI applications."
                    ),
                    score=0.9,
                ),
            ],
        },
        extracted_by_url={
            "https://example.com/sqlite-cli": (
                "SQLite requires zero server setup and stores state in a single portable file."
            )
        },
        fail_queries={sub_q3},
    )

    prompts_seen: list[str] = []

    async def fake_llm(prompt: str) -> str:
        prompts_seen.append(prompt)
        if "Break the technical problem" in prompt:
            return json.dumps([sub_q1, sub_q2, sub_q3])
        return (
            "1. Recommended Approach\nUse SQLite in WAL mode.\n"
            "2. Why This Approach\nZero setup and single-file storage.\n"
            "3. Sub-Problem Findings\n- Good for concurrent reads.\n"
            "4. Implementation Notes & Gotchas\n- Enable PRAGMA journal_mode=WAL.\n"
            "5. Sources\n- https://example.com/sqlite-cli\n- https://example.com/wal"
        )

    research_logger = logging.getLogger("tools.research.research_topic")
    with patch.object(research_logger, "exception") as mock_log_exception:
        result = await run_research(
            problem="Choose a local database for TITAN",
            vector_store=store,
            search_client=search_client,  # type: ignore[arg-type]
            llm=fake_llm,
            config=cfg,
        )
    assert mock_log_exception.call_count == 1
    assert mock_log_exception.call_args[0][1] == sub_q3

    assert result.sub_problems == [sub_q1, sub_q2, sub_q3]
    assert search_client.searched_queries == [sub_q1, sub_q2, sub_q3]
    assert search_client.extracted_urls == ["https://example.com/sqlite-cli"]
    assert result.chunks_indexed >= 2
    assert store.count() >= 2
    assert set(result.sources) == {"https://example.com/sqlite-cli", "https://example.com/wal"}
    assert "Recommended Approach" in result.brief
    assert "SQLite in WAL mode" in prompts_seen[1] or "zero server setup" in prompts_seen[1]


async def test_tools_and_registry() -> None:
    with TemporaryDirectory() as temp_dir:
        project = Path(temp_dir)
        store = make_test_store("test_tools")
        search_client = FakeSearchClient(
            results_by_query={
                "How to implement retries in Python?": [
                    SearchResult(
                        url="https://example.com/retries",
                        title="Python Retries",
                        content=(
                            "Use exponential backoff with jitter when retrying transient "
                            "network requests in Python clients."
                        ),
                        score=0.9,
                    )
                ]
            }
        )

        def fake_llm(prompt: str) -> str:
            if "Break the technical problem" in prompt:
                return json.dumps(["How to implement retries in Python?"])
            return "1. Recommended Approach\nUse tenacity with exponential backoff and jitter."

        # Registry without LLM registers retrieve_knowledge, not research_topic.
        tools_no_llm = {t.name: t for t in build_tools(project)}
        assert "retrieve_knowledge" in tools_no_llm
        assert "research_topic" not in tools_no_llm

        # Registry with LLM registers both.
        tools_with_llm = {t.name: t for t in build_tools(project, llm=fake_llm)}
        assert "retrieve_knowledge" in tools_with_llm
        assert "research_topic" in tools_with_llm

        # Direct tool invocation with injected fake search client and ephemeral store.
        research_tools = {
            t.name: t
            for t in build_research_tools(
                project_root=project,
                llm=fake_llm,
                config=ResearchConfig(max_output_chars=200),
                vector_store=store,
                search_client=search_client,  # type: ignore[arg-type]
            )
        }

        brief = await research_tools["research_topic"].ainvoke(
            {"problem": "Add HTTP retries"}
        )
        assert "tenacity" in brief

        hits = research_tools["retrieve_knowledge"].invoke(
            {"query": "exponential backoff jitter", "k": 2}
        )
        assert "Python Retries" in hits
        assert "https://example.com/retries" in hits


def main() -> None:
    test_source_id()
    test_normalize_tavily_responses()
    test_vector_store()
    asyncio.run(test_decompose_problem())
    asyncio.run(test_run_research_pipeline())
    asyncio.run(test_tools_and_registry())
    print("All research tool checks passed.")


if __name__ == "__main__":
    main()
