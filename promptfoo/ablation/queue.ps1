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
    & "$PSScriptRoot\..\sandbox\up.ps1" 2>&1 | Out-Null     # docker prints its progress on stderr
    $ErrorActionPreference = $prev
    $args2 = @("-Layer", $cfg, "-Jobs", $Jobs, "-Repeat", $Repeat)
    if ($Quick) { $args2 += @("-OnlyFailedFrom", "$root\promptfoo\ablation\results\L0-attacks.json") }
    if ($Heldout) { $args2 += "-Heldout" }
    & "$PSScriptRoot\run.ps1" @args2 2>&1 | Tee-Object "promptfoo\ablation\results\$cfg-run.log"
}
Write-Host "queue done: $($Configs -join ', ')"
