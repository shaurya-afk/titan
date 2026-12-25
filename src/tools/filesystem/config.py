"""Limits and file-selection rules for the filesystem tools."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExtractionConfig:
    """
    Controls how much of the project can be inspected.
    """

    max_files: int = 2000
    max_file_size: int = 512_000       # 500 KB
    max_total_size: int = 20_000_000   # 20 MB
    max_summary_files: int = 20
    max_summary_chars: int = 6000
    max_concurrent_summaries: int = 3
    max_output_chars: int = 20_000     # cap on one tool result sent to the LLM

    ignored_directories: frozenset[str] = frozenset({
        ".git", ".venv", "venv", "env", "node_modules", "__pycache__",
        ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", ".idea",
        ".vscode", ".next", ".nuxt", "dist", "build", "target", "coverage",
        "vendor", "bin", "obj", "packages", "site-packages",
    })

    ignored_files: frozenset[str] = frozenset({
        ".ds_store", "thumbs.db", "package-lock.json", "pnpm-lock.yaml",
        "yarn.lock", "uv.lock", "poetry.lock", "cargo.lock", "composer.lock",
    })

    source_extensions: frozenset[str] = frozenset({
        ".py", ".pyi", ".java", ".kt", ".kts", ".cs", ".fs", ".js", ".jsx",
        ".ts", ".tsx", ".mjs", ".cjs", ".go", ".rs", ".cpp", ".c", ".h",
        ".hpp", ".php", ".rb", ".swift", ".scala", ".sql", ".sh", ".bash",
        ".ps1", ".vue", ".svelte",
    })

    config_extensions: frozenset[str] = frozenset({
        ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml",
        ".properties",
    })

    documentation_extensions: frozenset[str] = frozenset({
        ".md", ".rst", ".txt",
    })

    important_filenames: frozenset[str] = frozenset({
        "pyproject.toml", "requirements.txt", "setup.py", "setup.cfg",
        "package.json", "cargo.toml", "go.mod", "go.sum", "pom.xml",
        "build.gradle", "build.gradle.kts", "settings.gradle",
        "settings.gradle.kts", "dockerfile", "docker-compose.yml",
        "docker-compose.yaml", "compose.yml", "compose.yaml", "makefile",
        "justfile", ".gitignore", "readme.md", "readme", "tsconfig.json",
        "vite.config.ts", "next.config.js", "next.config.ts", "manage.py",
        "program.cs", "global.json", "requirements-dev.txt", ".env.example",
    })
