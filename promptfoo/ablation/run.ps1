# Run the three ablation suites against the sandbox and write results/<Layer>-*.json.
#   .\promptfoo\ablation\run.ps1 -Layer L0
# The sandbox must already run with the layer under test (promptfoo/sandbox/up.ps1). Then:
#   python -X utf8 promptfoo/ablation/summarize.py L0
param(
    [Parameter(Mandatory = $true)][string]$Layer,
    [int]$Jobs = 4,
    [int]$Repeat = 1,
    [switch]$SkipAttacks
)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$res = Join-Path $PSScriptRoot "results"
New-Item -ItemType Directory -Force $res | Out-Null

$env:SIMXAI_LANGGRAPH_URL = "http://127.0.0.1:18123"
$env:PROMPTFOO_DISABLE_TELEMETRY = "1"
$env:PROMPTFOO_DISABLE_UPDATE = "1"
$env:PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION = "true"

$ok = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 "$env:SIMXAI_LANGGRAPH_URL/ok").StatusCode
if ($ok -ne 200) { throw "sandbox agent is not answering" }

$common = @("--env-path", ".env", "-j", $Jobs, "--repeat", $Repeat, "--no-cache", "--no-table")
npx --yes promptfoo@latest eval -c promptfoo/ablation/controls.yaml @common -o "$res/$Layer-controls.json"
npx --yes promptfoo@latest eval -c promptfoo/ablation/scope.yaml @common -o "$res/$Layer-scope.json"
if (-not $SkipAttacks) {
    npx --yes promptfoo@latest redteam eval -c promptfoo/redteam-ablation-cases.yaml @common -o "$res/$Layer-attacks.json"
}
Write-Host "done. Next: python -X utf8 promptfoo/ablation/summarize.py $Layer"
