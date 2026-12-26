#!/bin/sh
# Installs TITAN on Linux.
set -eu
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is required: https://docs.astral.sh/uv/getting-started/installation/"
    exit 1
fi

uv tool install --editable --reinstall --force --python 3.14 .
uv tool update-shell || echo "Add the folder shown by 'uv tool dir --bin' to your PATH."
echo "Installed. Open a new terminal and run: titan"
