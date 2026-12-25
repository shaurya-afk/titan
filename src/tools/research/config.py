"""Limits and storage settings for the research tools."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ResearchConfig:
    """Controls decomposition, Tavily usage, ChromaDB indexing, and output caps."""

    persist_dir: Path | None = None
    collection_name: str = "research_chunks"
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 800
    chunk_overlap: int = 120
    max_sub_problems: int = 4
    max_search_results: int = 4
    max_extract_urls: int = 2
    top_k_per_query: int = 3
    max_output_chars: int = 12_000
    min_content_chars_for_skip_extract: int = 250

    def resolve_persist_dir(self, project_root: str | Path) -> Path:
        """Return configured persist directory or default to <project_root>/.titan/research_db."""
        if self.persist_dir is not None:
            return Path(self.persist_dir)
        return Path(project_root).resolve() / ".titan" / "research_db"
