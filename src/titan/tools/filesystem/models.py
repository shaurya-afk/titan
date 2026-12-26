"""Data structures shared by the pipeline stages."""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ProjectFile:
    name: str
    path: str
    extension: str
    size: int
    category: str


@dataclass
class ProjectDocument:
    name: str
    path: str
    content: str
    size: int


@dataclass
class ProjectSummary:
    name: str
    path: str
    summary: str


@dataclass
class ProjectSnapshot:
    root: str
    files: list[ProjectFile] = field(default_factory=list)
    documents: list[ProjectDocument] = field(default_factory=list)
    summaries: list[ProjectSummary] = field(default_factory=list)
    skipped_files: int = 0
    total_size: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "files": [asdict(item) for item in self.files],
            "documents": [asdict(item) for item in self.documents],
            "summaries": [asdict(item) for item in self.summaries],
            "statistics": {
                "file_count": len(self.files),
                "document_count": len(self.documents),
                "summary_count": len(self.summaries),
                "skipped_files": self.skipped_files,
                "total_size": self.total_size,
            },
        }
