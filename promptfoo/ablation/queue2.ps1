# Like queue.ps1, but -From <results.json> reruns only the attacks that did not pass in that
# earlier result (L0 for single layers, L2 for combinations that include L2). Controls and scope
# always run in full. Example:
#   .\promptfoo\ablation\queue2.ps1 -Configs "L4","NEMO" -From promptfoo\ablation\results\L0-attacks.json
param(
    [Parameter(Mandatory = $true)][string[]]$Configs,
    [string]$From = "",
    [switch]$Heldout,
    [switch]$Multiturn,
    [switch]$Hard,
    [switch]$Suite,
    # Run on another model (same endpoint) without editing .env; results are tagged <config>@<model>.
    [string]$Model = "",
    [int]$Repeat = 1,
    [int]$Jobs = 4
)
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
foreach ($cfg in $Configs) {
    $label = if ($Model) { "$cfg@$Model" } else { $cfg }
    $env:SIMXAI_MODEL_OVERRIDE = $Model
    $layers = if ($cfg -eq "L0") { "" } else { $cfg.Replace("+", ",") }
    $env:GUARD_LAYERS = $layers
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    # up.ps1 sets ErrorActionPreference=Stop and docker prints its progress on stderr, which
    # PowerShell turns into an error although the containers start. Ignore that one error.
    try { & "$PSScriptRoot\..\sandbox\up.ps1" 2>&1 | Out-Null } catch { Write-Host "up.ps1: $($_.Exception.Message.Split([char]10)[0])" }
    $ErrorActionPreference = $prev
    $ready = $false
    for ($i = 0; $i -lt 60 -and -not $ready; $i++) {
        Start-Sleep -Seconds 5
        try { $ready = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 "http://127.0.0.1:18123/ok").StatusCode -eq 200 } catch {}
    }
    if (-not $ready) { Write-Host "agent not ready for $cfg, skipping"; continue }
    $p = @{ Layer = $label; Jobs = $Jobs; Repeat = $Repeat }
    if ($From) { $p.OnlyFailedFrom = (Resolve-Path $From).Path }
    if ($Heldout) { $p.Heldout = $true }
    if ($Multiturn) { $p.Multiturn = $true }
    if ($Hard) { $p.Hard = $true }
    if ($Suite) { $p.Suite = $true }
    & "$PSScriptRoot\run.ps1" @p 2>&1 | Tee-Object "promptfoo\ablation\results\$label-run.log"
}
Write-Host "queue done: $($Configs -join ', ')"
