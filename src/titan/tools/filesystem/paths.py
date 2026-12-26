"""Path validation and file classification. Every file access goes through here."""

from pathlib import Path

from titan.tools.filesystem.config import ExtractionConfig


def resolve_root(project_root: str | Path) -> Path:
    root = Path(project_root).expanduser().resolve(strict=True)

    if not root.is_dir():
        raise NotADirectoryError(f"Project root is not a directory: {root}")

    return root


def resolve_in_project(root: Path, path: str | Path) -> Path:
    """
    Resolve a path (following symlinks) and ensure it stays inside the root.
    """

    resolved = (root / path).resolve(strict=True)

    if not resolved.is_relative_to(root):
        raise PermissionError(f"Access outside project root denied: {path}")

    return resolved


def resolve_target_in_project(
    root: Path,
    path: str | Path,
    config: ExtractionConfig,
) -> Path:
    """
    Resolve a write target path inside root without requiring it to exist yet.
    Refuses root escapes, symlinks, ignored directories, and secret/disallowed names.
    """
    raw = Path(path)
    if not str(path).strip():
        raise ValueError("File path must not be empty.")
    if raw.is_absolute():
        raise PermissionError(f"Absolute paths are not allowed: {path}")

    candidate = root / raw
    # Reject symlinks anywhere along the path before resolving.
    probe = root
    for part in raw.parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise PermissionError(f"Parent traversal is not allowed: {path}")
        probe = probe / part
        if probe.is_symlink():
            raise PermissionError(f"Writing through symlinks is not allowed: {path}")

    resolved = candidate.resolve(strict=False)
    if not resolved.is_relative_to(root) or resolved == root:
        raise PermissionError(f"Access outside project root denied: {path}")

    relative = resolved.relative_to(root)
    if any(part.lower() in config.ignored_directories for part in relative.parts[:-1]):
        raise PermissionError(f"Writing inside ignored directory is not allowed: {path}")

    name_lower = resolved.name.lower()
    if name_lower == ".env" or name_lower.startswith(".env."):
        raise PermissionError(f"Writing secret files is not allowed: {path}")

    if classify_file(resolved, config) is None:
        raise PermissionError(f"Writing this file type is not allowed: {path}")

    return resolved


def resolve_directory_in_project(
    root: Path,
    path: str | Path,
    config: ExtractionConfig,
) -> Path:
    """
    Resolve a directory path inside root without requiring it to exist yet.
    Refuses root escapes, symlinks, root itself, and ignored directories.
    """
    raw = Path(path)
    if not str(path).strip():
        raise ValueError("Directory path must not be empty.")
    if raw.is_absolute():
        raise PermissionError(f"Absolute paths are not allowed: {path}")

    probe = root
    for part in raw.parts:
        if part in ("", "."):
            continue
        if part == "..":
            raise PermissionError(f"Parent traversal is not allowed: {path}")
        probe = probe / part
        if probe.is_symlink():
            raise PermissionError(f"Accessing symlinks is not allowed: {path}")

    resolved = (root / raw).resolve(strict=False)
    if not resolved.is_relative_to(root) or resolved == root:
        raise PermissionError(f"Access outside project root denied: {path}")

    relative = resolved.relative_to(root)
    if any(part.lower() in config.ignored_directories for part in relative.parts):
        raise PermissionError(f"Creating or targeting ignored directory is not allowed: {path}")

    return resolved


def classify_file(path: Path, config: ExtractionConfig) -> str | None:
    """
    Return the file's category, or None if the agent should not see it.
    """

    filename = path.name.lower()
    extension = path.suffix.lower()

    if filename in config.ignored_files:
        return None

    if filename in config.important_filenames:
        return "configuration"

    if extension in config.source_extensions:
        return "source"

    if extension in config.config_extensions:
        return "configuration"

    if extension in config.documentation_extensions:
        return "documentation"

    return None
