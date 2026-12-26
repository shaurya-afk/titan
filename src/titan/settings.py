"""The one place that decides which model TITAN uses."""

import os
from pathlib import Path

from dotenv import dotenv_values

# TITAN's own folder when run from source or an editable install. The .env of the
# project being worked on is never read.
_ROOT = Path(__file__).resolve().parents[2]


def get_model() -> str:
    """Return the model configured for TITAN, with no model ID in source code."""
    from_file = dotenv_values(_ROOT / ".env").get("NVIDIA_MODEL")
    configured = os.getenv("NVIDIA_MODEL") or from_file
    if not configured:
        raise RuntimeError(
            f"NVIDIA_MODEL is not configured. Set it in {_ROOT / '.env'} "
            "or in the environment."
        )
    return str(configured)
