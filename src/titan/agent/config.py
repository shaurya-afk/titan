"""Per-user settings, stored in ~/.titan/config.json, never in a project."""

import getpass
import json
import os
from pathlib import Path

from titan.settings import get_model

HOME = Path.home() / ".titan"
CONFIG_FILE = HOME / "config.json"


def _read() -> dict:
    try:
        return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot read {CONFIG_FILE}: {exc}. Delete it and run titan again.")


def _save(data: dict) -> None:
    HOME.mkdir(exist_ok=True)
    # Create with owner-only permissions (Windows ignores this mode).
    descriptor = os.open(CONFIG_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        json.dump(data, file)
    os.chmod(CONFIG_FILE, 0o600)


def load_settings(setup: bool = False) -> tuple[str, str]:
    """Return (api_key, model), asking for the key if none is stored.
    Environment variables override the file."""
    data = _read()
    api_key = None if setup else os.getenv("NVIDIA_API_KEY") or data.get("api_key")

    if not api_key:
        api_key = getpass.getpass("Enter your NVIDIA API key (input is hidden): ").strip()
        if not api_key:
            raise SystemExit("No API key entered.")
        data["api_key"] = api_key
        _save(data)
        print(f"Saved to {CONFIG_FILE}")

    return api_key, get_model()
