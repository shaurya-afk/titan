"""Terminal output. All model and file text is sanitized and never read as markup."""

import difflib
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.spinner import Spinner
from rich.text import Text

console = Console(highlight=False)
_live: Live | None = None
MAX_PREVIEW_BYTES = 512_000


def clean(value: object) -> str:
    """Escape control characters so text cannot move the cursor or hide output."""
    text = str(value).replace("\r\n", "\n")
    return "".join(
        c if c.isprintable() or c in "\n\t" else repr(c)[1:-1] for c in text
    )


def out(text: object = "", style: str = "") -> None:
    console.print(Text(clean(text), style=style), soft_wrap=True)


def _show(renderable) -> None:
    global _live
    if not console.is_terminal:
        return
    if _live is None:
        _live = Live(console=console, transient=True, refresh_per_second=12)
        _live.start()
    _live.update(renderable)


def stop() -> None:
    global _live
    if _live is not None:
        _live.stop()
        _live = None


def thinking() -> None:
    _show(Spinner("dots", text="Thinking..."))


def streaming(buffer: str) -> None:
    """Preview only the last lines while streaming, to avoid redraw glitches."""
    lines = clean(buffer).splitlines()[-max(3, console.height - 4):]
    _show(Text("\n".join(lines)))


def reply(text: str) -> None:
    stop()
    console.print(Markdown(clean(text), hyperlinks=False))


def tool_line(name: str, args: dict) -> None:
    stop()
    detail = (
        args.get("path") or args.get("directory") or args.get("source")
        or args.get("query") or args.get("url") or args.get("problem") or ""
    )
    if args.get("destination"):
        detail = f"{detail} -> {args['destination']}"
    out(f"  · {name}  {detail}", "dim")


def _read(root: Path, path: str) -> str | None:
    """Current content for a preview; None if missing or not safe to show."""
    target = (root / path).resolve()
    if (
        not target.is_relative_to(root)
        or target.name.startswith(".env")
        or not target.is_file()
        or target.stat().st_size > MAX_PREVIEW_BYTES
    ):
        return None
    return target.read_text(encoding="utf-8", errors="replace")


def _diff(old: str, new: str) -> None:
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm=""))[2:]
    if not lines:
        out("    (no visible change: whitespace or line endings only, or empty)", "yellow")
    for line in lines:
        style = {"+": "green", "-": "red", "@": "cyan"}.get(line[:1], "dim")
        out(f"    {line}", style)


def show_change(name: str, args: dict, root: Path) -> None:
    """Show what a write tool is about to do, before the user approves it."""
    stop()
    path = str(args.get("path", ""))
    out()
    out(f"{name}  {path or args.get('source', '')}", "bold yellow")

    try:
        current = _read(root, path) if path else None

        if name == "write_file":
            if current is None and (root / path).exists():
                out("    Overwrites an existing file that cannot be previewed.", "red")
            _diff(current or "", str(args.get("content", "")))
        elif name == "edit_file":
            old, new = str(args.get("target", "")), str(args.get("replacement", ""))
            if current is not None and old in current:
                _diff(current, current.replace(old, new, 1))
            else:
                _diff(old, new)
        elif name == "delete_file":
            if current is None:
                out("    Deletes this file (no preview available).", "red")
            else:
                _diff(current, "")
        elif name == "move_file":
            destination = str(args.get("destination", ""))
            out(f"    {args.get('source', '')} -> {destination}")
            if (root / destination).exists():
                out("    The destination exists and will be overwritten.", "red")
        else:
            out(f"    Creates directory {path}")
    except (OSError, ValueError) as exc:
        out(f"    Preview failed: {exc}", "red")
        for key, value in args.items():
            out(f"    {key}: {value}")


def error(exc: Exception) -> None:
    stop()
    kind = type(exc).__name__
    messages = {
        "AuthenticationError": "NVIDIA rejected the API key. Run: titan --setup",
        "RateLimitError": "Rate limit reached. Wait a moment and try again.",
        "NotFoundError": "The model or endpoint was not found. Check /model.",
        "APIConnectionError": "Could not connect. Check your internet connection.",
        "APITimeoutError": "The request timed out. Try again.",
    }
    for suffix, message in messages.items():
        if kind.endswith(suffix):
            out(message, "red")
            return
    first_line = (str(exc).splitlines() or [""])[0][:200]
    out(f"{kind}: {first_line}", "red")
