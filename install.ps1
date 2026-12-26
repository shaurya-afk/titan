# Installs TITAN on Windows.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv is required: https://docs.astral.sh/uv/getting-started/installation/"
    exit 1
}

uv tool install --editable --reinstall --force --python 3.14 .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

uv tool update-shell
if ($LASTEXITCODE -ne 0) { Write-Host "Add the folder shown by 'uv tool dir --bin' to your PATH." }
Write-Host "Installed. Open a new terminal and run: titan"
