"""
The full pipeline: scan -> read -> (optionally) summarize.

This is for the harness to call. It is deliberately not exposed as an LLM
tool, because returning every file would flood the context window.
"""

import logging
from pathlib import Path

from titan.tools.filesystem.config import ExtractionConfig
from titan.tools.filesystem.models import ProjectSnapshot, ProjectSummary
from titan.tools.filesystem.paths import resolve_root
from titan.tools.filesystem.reader import extract_documents
from titan.tools.filesystem.scanner import scan_files
from titan.tools.filesystem.summarizer import LLM, summarize_documents

logger = logging.getLogger(__name__)


class ProjectContextExtractor:
    """
    Read-only inspection of one local project.
    """

    def __init__(
        self,
        project_root: str | Path,
        config: ExtractionConfig | None = None,
    ) -> None:
        self.config = config or ExtractionConfig()
        self.root = resolve_root(project_root)

    async def extract(
        self,
        *,
        include_summaries: bool = False,
        llm: LLM | None = None,
    ) -> ProjectSnapshot:
        if include_summaries and llm is None:
            raise ValueError("An LLM callable is required when include_summaries=True.")

        files = scan_files(self.root, self.config)
        logger.info("Discovered %s relevant files.", len(files))

        documents = extract_documents(self.root, files, self.config)

        summaries: list[ProjectSummary] = []

        if include_summaries:
            summaries = await summarize_documents(documents, llm, self.config)

        return ProjectSnapshot(
            root=str(self.root),
            files=files,
            documents=documents,
            summaries=summaries,
            skipped_files=len(files) - len(documents),
            total_size=sum(document.size for document in documents),
        )
