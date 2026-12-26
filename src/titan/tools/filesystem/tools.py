"""
LangChain tools for the filesystem stages.

The project root is bound when the tools are built, so the LLM can never
choose which project it is reading.

These tools run in the agent's own process, NOT inside Bubblewrap. The path
checks in paths.py and reader.py are what confine them.
"""

from pathlib import Path

from langchain_core.tools import BaseTool, ToolException, tool

from titan.tools.filesystem.config import ExtractionConfig
from titan.tools.filesystem.paths import (
    resolve_directory_in_project,
    resolve_root,
    resolve_target_in_project,
)
from titan.tools.filesystem.project_map import create_project_map, render_tree
from titan.tools.filesystem.reader import extract_documents, read_file
from titan.tools.filesystem.scanner import scan_files
from titan.tools.filesystem.summarizer import LLM, summarize_documents


def build_filesystem_tools(
    project_root: str | Path,
    config: ExtractionConfig | None = None,
    llm: LLM | None = None,
    enable_write: bool = False,
) -> list[BaseTool]:
    config = config or ExtractionConfig()
    root = resolve_root(project_root)

    def truncate(text: str) -> str:
        if len(text) <= config.max_output_chars:
            return text
        return text[: config.max_output_chars] + "\n[output truncated: narrow the request]"

    @tool
    def list_files(directory: str = "", offset: int = 0, limit: int = 100) -> str:
        """List readable project files, optionally under one directory.
        Use offset and limit to page through large projects."""
        prefix = directory.strip("/")
        prefix = "" if prefix in ("", ".") else f"{prefix}/"
        matches = sorted(
            (f for f in scan_files(root, config) if f.path.startswith(prefix)),
            key=lambda f: f.path,
        )
        offset, limit = max(0, offset), max(1, min(limit, 200))
        page = matches[offset : offset + limit]

        if not page:
            return f"No files found ({len(matches)} matched in total)."

        lines = [f"{f.path} ({f.category}, {f.size} bytes)" for f in page]
        lines.append(f"[showing {offset + 1}-{offset + len(page)} of {len(matches)}]")
        return truncate("\n".join(lines))

    @tool
    def get_project_map(max_depth: int = 3) -> str:
        """Show the project's directory tree. Use only when you don't know where
        something is and the project notes don't say."""
        tree = create_project_map(scan_files(root, config))
        return truncate("\n".join(render_tree(tree, max(1, max_depth)))) or "Project is empty."

    @tool("read_file")
    def read_file_tool(path: str, start_line: int = 1, max_lines: int = 200) -> str:
        """Read a text file, given relative to the project root, with line numbers.
        Use start_line and max_lines to read only the part you need."""
        try:
            document = read_file(root, path, config)
        except (OSError, ValueError) as exc:
            raise ToolException(str(exc)) from exc

        lines = document.content.splitlines()
        start = max(1, start_line)
        selected = lines[start - 1 : start - 1 + max(1, max_lines)]

        if not selected:
            return f"No lines to show ({document.path} has {len(lines)} lines)."

        body = "\n".join(f"{n}: {line}" for n, line in enumerate(selected, start))
        footer = f"\n[lines {start}-{start + len(selected) - 1} of {len(lines)}]"
        return truncate(body) + footer

    read_file_tool.handle_tool_error = True
    tools: list[BaseTool] = [get_project_map, list_files, read_file_tool]

    if llm is not None:

        @tool
        async def summarize_files(paths: list[str]) -> str:
            """Summarize up to 20 source files. Cheaper on context than reading
            each one in full."""
            wanted = set(paths)
            files = [f for f in scan_files(root, config) if f.path in wanted]
            documents = extract_documents(root, files, config)
            summaries = await summarize_documents(documents, llm, config)
            text = "\n\n".join(f"## {s.path}\n{s.summary}" for s in summaries)
            return truncate(text) or "Nothing could be summarized."

        tools.append(summarize_files)

    if enable_write:

        @tool("write_file")
        def write_file_tool(path: str, content: str) -> str:
            """Create or overwrite a text file inside the project root.
            Refuses ignored directories, symlinks, and secret files."""
            try:
                target = resolve_target_in_project(root, path, config)
                encoded = content.encode("utf-8")
                if len(encoded) > config.max_file_size:
                    raise ValueError(f"Content exceeds file size limit ({config.max_file_size} bytes).")
                if b"\x00" in encoded:
                    raise ValueError("Binary content cannot be written with write_file.")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
            except (OSError, ValueError) as exc:
                raise ToolException(str(exc)) from exc

            rel = target.relative_to(root).as_posix()
            return f"Wrote {len(encoded)} bytes to {rel}."

        write_file_tool.handle_tool_error = True

        @tool("edit_file")
        def edit_file_tool(path: str, target: str, replacement: str) -> str:
            """Replace an exact unique snippet inside an existing project file.
            Fails if the target text is missing or appears more than once."""
            if not target:
                raise ToolException("Target text must not be empty.")
            try:
                resolved = resolve_target_in_project(root, path, config)
                if not resolved.is_file():
                    raise FileNotFoundError(f"File not found: {path}")
                existing = resolved.read_text(encoding="utf-8")
                occurrences = existing.count(target)
                if occurrences == 0:
                    raise ValueError(f"Target text not found in {path}.")
                if occurrences > 1:
                    raise ValueError(
                        f"Target text appeared {occurrences} times in {path}; provide more context."
                    )
                updated = existing.replace(target, replacement, 1)
                if len(updated.encode("utf-8")) > config.max_file_size:
                    raise ValueError("Updated content exceeds file size limit.")
                resolved.write_text(updated, encoding="utf-8")
            except (OSError, ValueError) as exc:
                raise ToolException(str(exc)) from exc

            rel = resolved.relative_to(root).as_posix()
            return f"Updated {rel} (1 replacement)."

        edit_file_tool.handle_tool_error = True

        @tool("delete_file")
        def delete_file_tool(path: str) -> str:
            """Delete a regular file inside the project root.
            Always requires explicit user allow/reject approval before executing."""
            try:
                resolved = resolve_target_in_project(root, path, config)
                if not resolved.exists():
                    raise FileNotFoundError(f"File not found: {path}")
                if not resolved.is_file():
                    raise ValueError(f"Not a regular file: {path}")
                rel = resolved.relative_to(root).as_posix()
                resolved.unlink()
            except (OSError, ValueError) as exc:
                raise ToolException(str(exc)) from exc
            return f"Deleted {rel}."

        delete_file_tool.handle_tool_error = True

        @tool("move_file")
        def move_file_tool(source: str, destination: str) -> str:
            """Move or rename a regular file inside the project root.
            Requires approval if source or destination is a protected file."""
            try:
                src_path = resolve_target_in_project(root, source, config)
                dst_path = resolve_target_in_project(root, destination, config)
                if not src_path.exists():
                    raise FileNotFoundError(f"Source file not found: {source}")
                if not src_path.is_file():
                    raise ValueError(f"Source is not a regular file: {source}")
                if dst_path.exists() and dst_path.is_dir():
                    raise ValueError(f"Destination is a directory: {destination}")
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                src_rel = src_path.relative_to(root).as_posix()
                dst_rel = dst_path.relative_to(root).as_posix()
                src_path.replace(dst_path)
            except (OSError, ValueError) as exc:
                raise ToolException(str(exc)) from exc
            return f"Moved {src_rel} -> {dst_rel}."

        move_file_tool.handle_tool_error = True

        @tool("create_directory")
        def create_directory_tool(path: str) -> str:
            """Create a directory (including parent directories) inside the project root."""
            try:
                resolved = resolve_directory_in_project(root, path, config)
                if resolved.exists() and not resolved.is_dir():
                    raise ValueError(f"Path already exists and is not a directory: {path}")
                resolved.mkdir(parents=True, exist_ok=True)
                rel = resolved.relative_to(root).as_posix()
            except (OSError, ValueError) as exc:
                raise ToolException(str(exc)) from exc
            return f"Created directory {rel}."

        create_directory_tool.handle_tool_error = True

        tools.extend([
            write_file_tool,
            edit_file_tool,
            delete_file_tool,
            move_file_tool,
            create_directory_tool,
        ])

    return tools
