param([string]$Python = '3.12')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$env:UV_PROJECT_ENVIRONMENT = Join-Path $projectRoot '.venv-geosdk'
$env:UV_CACHE_DIR = Join-Path $projectRoot '.uv-cache'
uv sync --python $Python --all-extras --locked
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
