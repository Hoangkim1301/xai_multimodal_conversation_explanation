param(
    [ValidateSet("smoke")]
    [string]$Suite = "smoke"
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$evalExe = Join-Path $repoRoot ".venv\Scripts\simxai-eval.exe"
$langGraphUrl = "http://127.0.0.1:8123"
$apiUrl = "http://127.0.0.1:8001"

if (-not (Test-Path -LiteralPath $evalExe)) { throw "Missing evaluation CLI: $evalExe" }

function Invoke-Checked {
    param(
        [string]$FilePath,
        [string[]]$Arguments
    )
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $FilePath $($Arguments -join ' ')"
    }
}

try {
    Write-Host "Checking the normal application services..."
    $null = Invoke-WebRequest -UseBasicParsing -Uri "$apiUrl/health" -TimeoutSec 5
    $null = Invoke-WebRequest -UseBasicParsing -Uri "$langGraphUrl/ok" -TimeoutSec 5

    Write-Host "Validating suite '$Suite'..."
    Invoke-Checked $evalExe @("validate", "--suite", $Suite)

    Write-Host "Running prompts and observing the agent trace..."
    $runOutput = @(& $evalExe "run" "--suite" $Suite "--profile" "live_server" `
        "--langgraph-url" $langGraphUrl "--api-url" $apiUrl 2>&1)
    $runOutput | ForEach-Object { Write-Host $_ }
    if ($LASTEXITCODE -ne 0) { throw "Evaluation run failed with exit code $LASTEXITCODE" }

    $runLine = $runOutput | Where-Object { $_ -match "^Created evaluation run: " } | Select-Object -Last 1
    if ($null -eq $runLine -or $runLine -notmatch "^Created evaluation run: (?<id>\S+)") {
        throw "The evaluation CLI did not print a run ID"
    }
    $runId = $Matches.id

    Write-Host "Scoring deterministic behavior and preserving the observed trace..."
    Invoke-Checked $evalExe @("score", "--run-id", $runId)

    Write-Host "Generating report..."
    Invoke-Checked $evalExe @("report", "--run-id", $runId)

    Write-Host "Evaluation complete. Run: $runId"
    Write-Host "Artifacts: $(Join-Path $repoRoot "evaluation\results\runs\$runId")"
}
catch {
    Write-Error $_
    exit 1
}
