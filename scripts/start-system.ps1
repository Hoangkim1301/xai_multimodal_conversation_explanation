param(
    [string]$ModelName = $env:AGENT_MODEL,

    [string]$ApiKey = $env:LLM_API_KEY,

    [string]$BackendPort = "8001",

    [string]$FrontendPort = "5173",

    [string]$LlmBaseUrl = $env:LLM_BASE_URL,

    [string]$LlmProvider = $env:LLM_PROVIDER,

    # Langfuse label of simxai-system-prompt the agent uses (for example short or simple).
    # Empty keeps the production prompt.
    [string]$PromptLabel = $env:SYSTEM_PROMPT_LABEL
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot

# Keep explicitly supplied command-line values above environment and .env defaults.
$explicitParameters = @{}
foreach ($parameterName in $PSBoundParameters.Keys) {
    $explicitParameters[$parameterName] = $PSBoundParameters[$parameterName]
}

$dotenvPath = Join-Path $repoRoot ".env"
$dotenvSettings = @("LLM_PROVIDER", "LLM_BASE_URL", "LLM_API_KEY", "AGENT_MODEL", "SLACK_GATEWAY_ENABLED", "SYSTEM_PROMPT_LABEL", "SYSTEM_PROMPT_NAME")
if (Test-Path $dotenvPath) {
    $processEnvironment = [Environment]::GetEnvironmentVariables("Process")
    foreach ($line in Get-Content $dotenvPath) {
        if ($line -match '^\s*(?<name>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?<value>.*)\s*$') {
            $name = $Matches["name"]
            # RAG_* (document RAG), CODING_* (coding tool), GENUI_* (generative UI) SKILLS_* and SUBAGENTS_* settings are
            # read from .env too; the shell still wins.
            if (($name -notin $dotenvSettings -and $name -notlike "RAG_*" -and $name -notlike "CODING_*" -and $name -notlike "GENUI_*" -and $name -notlike "SKILLS_*" -and $name -notlike "SUBAGENTS_*") -or $processEnvironment.Contains($name)) {
            # RAG_* (document RAG), CODING_* (coding tool), GENUI_* (generative UI), MEMORY_* and SKILLS_* settings are
            # read from .env too; the shell still wins.
            if (($name -notin $dotenvSettings -and $name -notlike "RAG_*" -and $name -notlike "CODING_*" -and $name -notlike "GENUI_*" -and $name -notlike "MEMORY_*" -and $name -notlike "SKILLS_*") -or $processEnvironment.Contains($name)) {
            # RAG_* (document RAG), CODING_* (coding tool), GENUI_* (generative UI), SKILLS_*, MCP_* and GUARD_TIER_MODE settings are
            # read from .env too; the shell still wins.
            if (($name -notin $dotenvSettings -and $name -notlike "RAG_*" -and $name -notlike "CODING_*" -and $name -notlike "GENUI_*" -and $name -notlike "SKILLS_*" -and $name -notlike "MCP_*" -and $name -ne "GUARD_TIER_MODE") -or $processEnvironment.Contains($name)) {
                continue
            }

            $value = $Matches["value"].Trim()
            if ($value.Length -ge 2 -and
                (($value.StartsWith('"') -and $value.EndsWith('"')) -or
                 ($value.StartsWith("'") -and $value.EndsWith("'")))) {
                $value = $value.Substring(1, $value.Length - 2)
            }
            else {
                $value = ($value -replace '\s+#.*$', '').TrimEnd()
            }

            [Environment]::SetEnvironmentVariable($name, $value, "Process")
        }
    }
}

# Coding tool (CODING_ENABLED in .env). It runs commands on this machine, so it must never run
# next to the Slack gateway. Stop before starting anything if both are on.
$codingFlag = [Environment]::GetEnvironmentVariable("CODING_ENABLED", "Process")
$codingEnabled = [bool]$codingFlag -and ($codingFlag.Trim().ToLower() -in @("true", "1", "yes", "on"))
$env:CODING_ENABLED = if ($codingEnabled) { "true" } else { "false" }

$slackFlag = [Environment]::GetEnvironmentVariable("SLACK_GATEWAY_ENABLED", "Process")
$slackDisabled = [bool]$slackFlag -and ($slackFlag.Trim().ToLower() -in @("false", "0", "no", "off"))

if ($codingEnabled -and -not $slackDisabled) {
    Write-Host "CODING_ENABLED=true cannot run together with the Slack gateway." -ForegroundColor Red
    Write-Host "Change one variable in .env: SLACK_GATEWAY_ENABLED=false (keep coding), or CODING_ENABLED=false (keep Slack)." -ForegroundColor Red
    exit 1
}

# MCP client (MCP_ENABLED in .env). A stdio server runs a command on this machine, so with one in
# the config the Slack gateway must be off, as for coding mode.
$mcpFlag = [Environment]::GetEnvironmentVariable("MCP_ENABLED", "Process")
$mcpConfigPath = [Environment]::GetEnvironmentVariable("MCP_CONFIG", "Process")
if ([bool]$mcpFlag -and ($mcpFlag.Trim().ToLower() -in @("true", "1", "yes", "on")) -and -not $slackDisabled `
        -and $mcpConfigPath -and (Test-Path $mcpConfigPath)) {
    $mcpServers = (Get-Content $mcpConfigPath -Raw | ConvertFrom-Json).mcpServers
    $hasStdio = @($mcpServers.PSObject.Properties | Where-Object { $_.Value.command }).Count -gt 0
    if ($hasStdio) {
        Write-Host "MCP_ENABLED=true with stdio servers cannot run together with the Slack gateway." -ForegroundColor Red
        Write-Host "Change one variable in .env: SLACK_GATEWAY_ENABLED=false, or MCP_ENABLED=false." -ForegroundColor Red
        exit 1
    }
}

$environmentParameters = @{
    ModelName = "AGENT_MODEL"
    ApiKey = "LLM_API_KEY"
    LlmBaseUrl = "LLM_BASE_URL"
    LlmProvider = "LLM_PROVIDER"
    PromptLabel = "SYSTEM_PROMPT_LABEL"
}
foreach ($parameterName in $environmentParameters.Keys) {
    if (-not $explicitParameters.ContainsKey($parameterName)) {
        $environmentName = $environmentParameters[$parameterName]
        $environmentValue = [Environment]::GetEnvironmentVariable($environmentName, "Process")
        Set-Variable -Name $parameterName -Value $environmentValue -Scope Local
    }
}

foreach ($parameterName in $explicitParameters.Keys) {
    Set-Variable -Name $parameterName -Value $explicitParameters[$parameterName] -Scope Local
}

# Langfuse remains optional; local credentials come from its git-ignored env file.
$langfuseEnvPath = Join-Path $repoRoot "langfuse\.env"
if (Test-Path $langfuseEnvPath) {
    foreach ($line in Get-Content $langfuseEnvPath) {
        if ($line -match '^LANGFUSE_INIT_PROJECT_PUBLIC_KEY=(.+)$') {
            $env:LANGFUSE_PUBLIC_KEY = $Matches[1].Trim()
        }
        elseif ($line -match '^LANGFUSE_INIT_PROJECT_SECRET_KEY=(.+)$') {
            $env:LANGFUSE_SECRET_KEY = $Matches[1].Trim()
        }
    }
    $env:LANGFUSE_HOST = "http://localhost:3000"
}

if ($env:SYSTEM_PROMPT_NAME) {
    Write-Host "System prompt name: $($env:SYSTEM_PROMPT_NAME)"
}

# Coding mode reads its own Langfuse prompt unless SYSTEM_PROMPT_NAME names another one.
if ($codingEnabled -and -not $env:SYSTEM_PROMPT_NAME) {
    $env:SYSTEM_PROMPT_NAME = "simxai-system-prompt-coding"
    Write-Host "System prompt name: $($env:SYSTEM_PROMPT_NAME)"
}

if ($PromptLabel) {
    $env:SYSTEM_PROMPT_LABEL = $PromptLabel.Trim()
    Write-Host "System prompt label: $($env:SYSTEM_PROMPT_LABEL)"
}
elseif (Test-Path Env:\SYSTEM_PROMPT_LABEL) {
    Remove-Item Env:\SYSTEM_PROMPT_LABEL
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
$env:LLM_PROVIDER = if ($LlmProvider) { $LlmProvider } else { "openai-compatible" }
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
`$env:PYTHONUTF8 = '1'
langgraph dev --no-browser --no-reload --port 8123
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

# 4. Slack gateway (optional). Starts unless SLACK_GATEWAY_ENABLED is false in .env or the
# environment. It reads its own Slack tokens from the repo-root .env and refuses to start
# without them, so it never needs the tokens passed here.
if ($slackDisabled) {
    Write-Host "Slack gateway: disabled (SLACK_GATEWAY_ENABLED=$slackFlag)."
}
else {
    # Wait for the LangGraph Server first: the gateway checks it once at startup.
    $gatewayCommand = @"
Set-Location '$repoRoot'
if (Test-Path '$venvActivatePath') {
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
    . '$venvActivatePath'
}
Write-Host 'Waiting for the LangGraph Server on port 8123...'
for (`$i = 0; `$i -lt 60; `$i++) {
    try { Invoke-WebRequest -Uri 'http://localhost:8123/ok' -UseBasicParsing -TimeoutSec 2 | Out-Null; break }
    catch { Start-Sleep -Seconds 2 }
}
python -m slack_gateway
"@
    Start-Process powershell -ArgumentList @("-NoExit", "-Command", $gatewayCommand) | Out-Null
    Write-Host "Started Slack gateway. Set SLACK_GATEWAY_ENABLED=false in .env to skip it."
}
