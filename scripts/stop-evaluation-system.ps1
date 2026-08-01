param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]*$')]
    [string]$RunId
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$serviceRoot = Join-Path $repoRoot "evaluation\results\service-runs\$RunId"
$processFile = Join-Path $serviceRoot "service-processes.json"
if (-not (Test-Path -LiteralPath $processFile)) {
    throw "Missing service process record: $processFile"
}

$record = Get-Content -LiteralPath $processFile -Raw | ConvertFrom-Json
if ($record.run_id -ne $RunId) { throw "Service record run ID mismatch" }
$validated = @()
foreach ($expected in $record.processes) {
    $process = Get-CimInstance Win32_Process -Filter "ProcessId = $($expected.pid)"
    if ($null -eq $process) { throw "Recorded process $($expected.pid) is no longer running" }
    $commandLine = [string]$process.CommandLine
    if (-not $commandLine.Contains([string]$expected.repository_path)) {
        throw "Process $($expected.pid) repository identity mismatch"
    }
    if (-not $commandLine.Contains([string]$expected.expected_port)) {
        throw "Process $($expected.pid) port identity mismatch"
    }
    $validated += $process
}

foreach ($process in $validated) {
    Stop-Process -Id $process.ProcessId -Force
    Write-Host "Stopped evaluation process $($process.ProcessId)"
}
