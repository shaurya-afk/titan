"""Stage 1: discover relevant project files."""

import logging
from pathlib import Path

from titan.tools.filesystem.config import ExtractionConfig
from titan.tools.filesystem.models import ProjectFile
from titan.tools.filesystem.paths import classify_file

logger = logging.getLogger(__name__)


def scan_files(root: Path, config: ExtractionConfig) -> list[ProjectFile]:
    """
    Walk the project. Symlinks and ignored directories are skipped.
    `root` must already be resolved.
    """

    discovered: list[ProjectFile] = []
    pending_directories = [root]

    while pending_directories:
        current_directory = pending_directories.pop()

        try:
            entries = sorted(
                current_directory.iterdir(),
                key=lambda item: item.name.lower(),
            )
        except OSError:
            continue

        for entry in entries:
            if entry.is_symlink():
                continue

            if entry.is_dir():
                if entry.name.lower() not in config.ignored_directories:
                    pending_directories.append(entry)
                continue

            if not entry.is_file():
                continue

            category = classify_file(entry, config)

            if category is None:
                continue

            try:
                size = entry.stat().st_size
            except OSError:
                continue

            if size > config.max_file_size:
                continue

            discovered.append(
                ProjectFile(
                    name=entry.name,
                    path=entry.relative_to(root).as_posix(),
                    extension=entry.suffix.lower(),
                    size=size,
                    category=category,
                )
            )

            if len(discovered) >= config.max_files:
                logger.warning("Maximum project file limit reached: %s", config.max_files)
                return discovered

    return discovered
