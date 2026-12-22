param([ValidateSet("cpu","gpu")][string]$ProfileName = "cpu")
$ErrorActionPreference = "Stop"
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $exe = ".\.venv-$ProfileName\Scripts\python.exe"
    & $exe -B -m unittest discover -s tests -v
    if ($LASTEXITCODE) { throw "Unit tests failed" }
    & $exe -B scripts/verify_environment.py --profile $ProfileName
    if ($LASTEXITCODE) { throw "Environment verification failed" }
} finally { Pop-Location }
