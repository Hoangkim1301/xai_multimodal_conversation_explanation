# Run several guard configurations one after another, so nobody has to babysit the terminal.
#   .\promptfoo\ablation\queue.ps1 -Configs "L5","NEMO" -Quick
#   .\promptfoo\ablation\queue.ps1 -Configs "L0","L2","L2+L3" -Repeat 3
#   .\promptfoo\ablation\queue.ps1 -Configs "L0","L2" -Heldout
# A config is a layer name or layers joined by "+"; "L0" means no guards. The result name is the
# config with "+" kept (results/L2+L3-attacks.json). -Quick reruns only the attacks that failed at L0.
param(
    [Parameter(Mandatory = $true)][string[]]$Configs,
    [switch]$Quick,
    [switch]$Heldout,
    [int]$Repeat = 1,
    [int]$Jobs = 4
)
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
foreach ($cfg in $Configs) {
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
    $p = @{ Layer = $cfg; Jobs = $Jobs; Repeat = $Repeat }
    if ($Quick) { $p.OnlyFailedFrom = "$root\promptfoo\ablation\results\L0-attacks.json" }
    if ($Heldout) { $p.Heldout = $true }
    & "$PSScriptRoot\run.ps1" @p 2>&1 | Tee-Object "promptfoo\ablation\results\$cfg-run.log"
}
Write-Host "queue done: $($Configs -join ', ')"
