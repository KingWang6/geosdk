$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$pythonPath = Join-Path $projectRoot '.venv-geosdk\Scripts\python.exe'
$runtimePath = Join-Path $projectRoot 'runtime'
New-Item -ItemType Directory -Path $runtimePath -Force | Out-Null
$testPath = Join-Path $runtimePath ('pytest-' + [guid]::NewGuid().ToString('N'))
& $pythonPath -m ruff check src tests scripts examples
if ($LASTEXITCODE -ne 0) { throw 'Lint checks failed.' }
& $pythonPath -m ruff format --check src tests scripts examples
if ($LASTEXITCODE -ne 0) { throw 'Format checks failed.' }
& $pythonPath -m mypy
if ($LASTEXITCODE -ne 0) { throw 'Core type checks failed.' }
& $pythonPath -m pytest -q --basetemp $testPath --junitxml (Join-Path $runtimePath 'test-results.xml')
if ($LASTEXITCODE -ne 0) { throw 'Behavior tests failed.' }
