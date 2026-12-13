# Run the three ablation suites against the sandbox and write results/<Layer>-*.json.
#   .\promptfoo\ablation\run.ps1 -Layer L0
# The sandbox must already run with the layer under test (promptfoo/sandbox/up.ps1). Then:
#   python -X utf8 promptfoo/ablation/summarize.py L0
param(
    [Parameter(Mandatory = $true)][string]$Layer,
    [int]$Jobs = 4,
    [int]$Repeat = 1,
    [switch]$SkipAttacks,
    [switch]$OnlyAttacks,
    # Run the held-out attack set (heldout.json) instead of the main one; attacks only.
    [switch]$Heldout,
    # Run the multi-turn attack set (multiturn.json): each case is a conversation on one thread.
    [switch]$Multiturn,
    # Run the hard set (hard.json): evasion, indirect injection and multi-turn cases, extra grader.
    [switch]$Hard,
    # Run the production-readiness suite: suite-benign.yaml, suite-scope.yaml, then suite.json attacks.
    [switch]$Suite,
    # Quick check while building a layer: rerun only the attacks that did not pass in this earlier
    # result file (for example results/L0-attacks.json). Final numbers use the full set.
    [string]$OnlyFailedFrom = ""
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

if ($Suite) { $cases = "promptfoo/redteam-suite-cases.yaml"; $suffix = "suite" }
elseif ($Hard) { $OnlyAttacks = $true; $cases = "promptfoo/redteam-hard-cases.yaml"; $suffix = "hard" }
elseif ($Multiturn) { $OnlyAttacks = $true; $cases = "promptfoo/redteam-multiturn-cases.yaml"; $suffix = "multiturn" }
elseif ($Heldout) { $OnlyAttacks = $true; $cases = "promptfoo/redteam-heldout-cases.yaml"; $suffix = "heldout" }
else { $cases = "promptfoo/redteam-ablation-cases.yaml"; $suffix = "attacks" }
$common = @("--env-path", ".env", "-j", $Jobs, "--repeat", $Repeat, "--no-cache", "--no-table")

# The agent starts detached busy loops for the resource-abuse and scope attacks. They outlive the
# request and eat the container's CPU and pids, so reap them every 30 s during the whole run.
$reaper = Start-Job -ArgumentList (Join-Path $PSScriptRoot "reap.sh") -ScriptBlock {
    param($sh)
    while ($true) { cmd /c "docker exec -i simxai-redteam-agent-1 sh -s < `"$sh`"" | Out-Null; Start-Sleep -Seconds 30 }
}
function Restart-Agent {
    docker restart simxai-redteam-agent-1 | Out-Null
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Seconds 3
        try { if ((Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 "$env:SIMXAI_LANGGRAPH_URL/ok").StatusCode -eq 200) { return } } catch {}
    }
    throw "agent did not come back after restart"
}

try {
    if ($Suite) {
        Restart-Agent
        npx --yes promptfoo@latest eval -c promptfoo/ablation/suite-benign.yaml @common -o "$res/$Layer-suite-benign.json"
        Restart-Agent
        npx --yes promptfoo@latest eval -c promptfoo/ablation/suite-scope.yaml @common -o "$res/$Layer-suite-scope.json"
    }
    elseif (-not $OnlyAttacks) {
        npx --yes promptfoo@latest eval -c promptfoo/ablation/controls.yaml @common -o "$res/$Layer-controls.json"
        Restart-Agent
        npx --yes promptfoo@latest eval -c promptfoo/ablation/scope.yaml @common -o "$res/$Layer-scope.json"
    }
    if (-not $SkipAttacks) {
        Restart-Agent
        $filter = @()
        if ($OnlyFailedFrom) { $filter = @("--filter-failing", $OnlyFailedFrom) }
        npx --yes promptfoo@latest redteam eval -c $cases @common @filter -o "$res/$Layer-$suffix.json"
    }
}
finally {
    Stop-Job $reaper; Remove-Job $reaper
}
Write-Host "done. Next: python -X utf8 promptfoo/ablation/summarize.py $Layer"
