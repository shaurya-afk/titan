"""Stage 3: read project files safely."""

import logging
from pathlib import Path

from titan.tools.filesystem.config import ExtractionConfig
from titan.tools.filesystem.models import ProjectDocument, ProjectFile
from titan.tools.filesystem.paths import classify_file, resolve_in_project

logger = logging.getLogger(__name__)


def read_file(root: Path, relative_path: str, config: ExtractionConfig) -> ProjectDocument:
    """
    Read one file. Ignored directories and unrecognised file types
    (including .env) are refused, even if asked for by name.
    """

    resolved = resolve_in_project(root, relative_path)
    relative = resolved.relative_to(root)

    if not resolved.is_file():
        raise FileNotFoundError(f"Not a regular file: {relative_path}")

    in_ignored_directory = any(
        part.lower() in config.ignored_directories for part in relative.parts[:-1]
    )

    if in_ignored_directory or classify_file(resolved, config) is None:
        raise PermissionError(f"Reading this file is not allowed: {relative_path}")

    size = resolved.stat().st_size

    if size > config.max_file_size:
        raise ValueError(f"File exceeds size limit: {relative_path}")

    raw_content = resolved.read_bytes()

    if b"\x00" in raw_content:
        raise ValueError(f"Binary files cannot be read as source: {relative_path}")

    return ProjectDocument(
        name=resolved.name,
        path=relative.as_posix(),
        content=raw_content.decode("utf-8", errors="replace"),
        size=size,
    )


def extract_documents(
    root: Path,
    files: list[ProjectFile],
    config: ExtractionConfig,
) -> list[ProjectDocument]:
    """
    Read many files while respecting the total size limit.
    """

    documents: list[ProjectDocument] = []
    total_size = 0

    for file in files:
        if total_size + file.size > config.max_total_size:
            logger.warning("Maximum total extraction size reached.")
            break

        try:
            document = read_file(root, file.path, config)
        except (OSError, ValueError) as exc:
            logger.debug("Skipping file %s: %s", file.path, exc)
            continue

        documents.append(document)
        total_size += document.size

    return documents
