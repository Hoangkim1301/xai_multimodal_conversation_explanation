param(
    [string]$ModelName = $env:AGENT_MODEL,

    [string]$ApiKey = $env:LLM_API_KEY,

    [string]$BackendPort = "8001",

    [string]$FrontendPort = "5173",

    [string]$LlmBaseUrl = $env:LLM_BASE_URL,

    [string]$LlmProvider = $env:LLM_PROVIDER
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$localConfigPath = Join-Path $PSScriptRoot "start-system.local.ps1"

# Keep explicitly supplied command-line values. The local config is loaded
# below as a set of defaults, so it must not overwrite flags passed by the user.
$explicitParameters = @{}
foreach ($parameterName in $PSBoundParameters.Keys) {
    $explicitParameters[$parameterName] = $PSBoundParameters[$parameterName]
}

if (Test-Path $localConfigPath) {
    . $localConfigPath
}

foreach ($parameterName in $explicitParameters.Keys) {
    Set-Variable -Name $parameterName -Value $explicitParameters[$parameterName] -Scope Local
}

if (-not $LlmBaseUrl -and -not $ApiKey) {
    Write-Warning "No LLM_BASE_URL or LLM_API_KEY provided. Chat requests will fail until you configure them."
}

if (-not $ApiKey) {
    Write-Warning "No LLM_API_KEY provided. Chat requests may fail if your LLM endpoint requires authentication."
}

$backendPath = Join-Path $repoRoot "backend"
$frontendPath = Join-Path $repoRoot "frontend"
$venvActivatePath = Join-Path $repoRoot ".venv\Scripts\Activate.ps1"

Write-Host "Starting system with model: $ModelName"
Write-Host "LLM URL: $LlmBaseUrl"
Write-Host "LangGraph Server: http://localhost:8123"
Write-Host "Backend:  http://localhost:$BackendPort"
Write-Host "Frontend: http://localhost:$FrontendPort"

$env:AGENT_MODEL = $ModelName
$env:LLM_BASE_URL = $LlmBaseUrl
$env:LLM_PROVIDER = if ($LlmProvider) { $LlmProvider } else { "ollama" }
# Absolute path so both LangGraph Server (runs from repo root) and FastAPI
# (runs from backend/) resolve to the same uploads directory.
$env:UPLOAD_DIR = Join-Path $repoRoot "uploads"

if ($ApiKey) {
    $env:LLM_API_KEY = $ApiKey
}
elseif (Test-Path Env:\LLM_API_KEY) {
    Remove-Item Env:\LLM_API_KEY
}

# 1. LangGraph Server — serves /threads and /runs/stream (port 8123)
# Must run from repo root so langgraph.json is found.
$langgraphCommand = @"
Set-Location '$repoRoot'
`$env:UPLOAD_DIR = '$($env:UPLOAD_DIR)'
if (Test-Path '$venvActivatePath') {
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
    . '$venvActivatePath'
    Write-Host 'Activated virtual environment from .venv'
}
else {
    Write-Warning 'No .venv found; starting LangGraph Server with the current Python environment'
}
langgraph dev --no-browser --port 8123
"@

$langgraphArgs = @(
    "-NoExit",
    "-Command",
    $langgraphCommand
)

Start-Process powershell -ArgumentList $langgraphArgs | Out-Null

# 2. FastAPI — serves /upload, /health, /models (port 8001, eval suite only)
$backendCommand = @"
Set-Location '$backendPath'
`$env:UPLOAD_DIR = '$($env:UPLOAD_DIR)'
if (Test-Path '$venvActivatePath') {
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
    . '$venvActivatePath'
    Write-Host 'Activated virtual environment from .venv'
}
else {
    Write-Warning 'No .venv found; starting backend with the current Python environment'
}
python -m uvicorn src.api.app:app --host 0.0.0.0 --port $BackendPort
"@

$backendArgs = @(
    "-NoExit",
    "-Command",
    $backendCommand
)

Start-Process powershell -ArgumentList $backendArgs | Out-Null

# 3. Frontend — Vite dev server (port 5173)
$frontendArgs = @(
    "-NoExit",
    "-Command",
    "Set-Location '$frontendPath'; npm run dev -- --port $FrontendPort"
)

Start-Process powershell -ArgumentList $frontendArgs | Out-Null

Write-Host "Started 3 services: LangGraph Server (8123), FastAPI ($BackendPort), Frontend ($FrontendPort)."
