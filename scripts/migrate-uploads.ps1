# Copies uploads from the old place (repo\uploads) to the new one, once.
# The registries store absolute paths, so they are rewritten in the copy. The old folder stays.
param(
    [Parameter(Mandatory)][string]$From,
    [Parameter(Mandatory)][string]$To
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path (Join-Path $From "registry.json")) -or (Test-Path (Join-Path $To "registry.json"))) {
    return
}
$From = (Resolve-Path $From).Path
New-Item -ItemType Directory -Force $To | Out-Null
$To = (Resolve-Path $To).Path

Write-Host "Copying uploads from $From to $To ..."
Get-ChildItem -LiteralPath $From -Force | Where-Object { $_.Name -ne "registry.json" } |
    Copy-Item -Destination $To -Recurse -Force

# registry.json marks the copy as complete, so it appears last and in one step. An interrupted
# run leaves none, and the next start copies again.
$utf8 = New-Object System.Text.UTF8Encoding($false)
function Write-Rewritten([string]$Source, [string]$Target) {
    $text = [System.IO.File]::ReadAllText($Source, $utf8)
    $text = $text.Replace($From.Replace("\", "\\"), $To.Replace("\", "\\"))
    [System.IO.File]::WriteAllText($Target, $text, $utf8)
}
$instances = Join-Path $To "instances\instances.json"
if (Test-Path $instances) {
    Write-Rewritten $instances $instances
}
$partial = Join-Path $To "registry.json.tmp"
Write-Rewritten (Join-Path $From "registry.json") $partial
Move-Item -LiteralPath $partial -Destination (Join-Path $To "registry.json")
Write-Host "Done. You can delete $From once the models show up in the app."
