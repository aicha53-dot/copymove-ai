param([string]$Python = "python")
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Push-Location $root
try {
    $exe = ".\.venv-gpu\Scripts\python.exe"
    if (!(Test-Path $exe)) {
        & $Python -m venv ".venv-gpu"
        if ($LASTEXITCODE) { throw "venv creation failed" }
    }
    & $exe -c "import sys; assert sys.version_info[:2]==(3,13) and sys.maxsize > 2**32"
    if ($LASTEXITCODE) { throw "Requires Python 3.13 x64" }
    & $exe -m pip install -c results/environment/pip-freeze-gpu.txt -r requirements.txt -r requirements-app.txt -r requirements-dev.txt
    if ($LASTEXITCODE) { throw "Shared installation failed" }
    & $exe -m pip install -c results/environment/pip-freeze-gpu.txt -r requirements-gpu.txt
    if ($LASTEXITCODE) { throw "Torch installation failed" }
    & $exe -m pip check
    if ($LASTEXITCODE) { throw "Broken dependencies" }
} finally { Pop-Location }
