param(
    [ValidateSet("all", "api", "agent", "models", "file")]
    [string]$Suite = "all",

    [string]$TestFile = "",

    [string]$Filter = "",

    [switch]$VerboseOutput
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$backendDir = Join-Path $repoRoot "backend"
$pythonExe = Join-Path $repoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $pythonExe)) {
    throw "Python executable not found at $pythonExe. Create/activate .venv first."
}

if (-not (Test-Path $backendDir)) {
    throw "Backend directory not found at $backendDir."
}

$pytestArgs = @("-m", "pytest")

if (-not $VerboseOutput) {
    $pytestArgs += "-q"
}

switch ($Suite) {
    "all" {
        # No extra path needed; pytest uses backend/pyproject.toml testpaths.
    }
    "api" {
        $pytestArgs += "tests/api"
    }
    "agent" {
        $pytestArgs += "tests/agent"
    }
    "models" {
        $pytestArgs += "tests/models"
    }
    "file" {
        if ([string]::IsNullOrWhiteSpace($TestFile)) {
            throw "When -Suite file is used, provide -TestFile (example: tests/agent/tools/test_prediction.py)."
        }

        $pytestArgs += $TestFile
    }
}

if (-not [string]::IsNullOrWhiteSpace($Filter)) {
    $pytestArgs += @("-k", $Filter)
}

Push-Location $backendDir
try {
    & $pythonExe @pytestArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}