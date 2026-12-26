"""Stage 2: turn a file list into a nested project tree."""

from pathlib import PurePosixPath
from typing import Any

from titan.tools.filesystem.models import ProjectFile


def create_project_map(files: list[ProjectFile]) -> dict[str, Any]:
    """
    Directories map to dicts, files map to None.
    """

    tree: dict[str, Any] = {}

    for file in files:
        *directories, filename = PurePosixPath(file.path).parts
        current = tree

        for directory in directories:
            current = current.setdefault(directory, {})

        current[filename] = None

    return tree


def render_tree(tree: dict[str, Any], max_depth: int, depth: int = 0) -> list[str]:
    """
    Render the tree as indented lines, which costs far fewer tokens than JSON.
    """

    lines: list[str] = []
    indent = "  " * depth

    for name, child in sorted(tree.items()):
        if child is None:
            lines.append(f"{indent}{name}")
        elif depth + 1 < max_depth:
            lines.append(f"{indent}{name}/")
            lines.extend(render_tree(child, max_depth, depth + 1))
        else:
            lines.append(f"{indent}{name}/ ...")

    return lines
