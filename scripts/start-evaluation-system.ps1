param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_.-]*$')]
    [string]$RunId,

    [int]$LangGraphPort = 18123,

    [int]$ApiPort = 18001
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$serviceRoot = Join-Path $repoRoot "evaluation\results\service-runs\$RunId"
$evaluationRoot = (Resolve-Path (Join-Path $repoRoot "evaluation")).Path
$serviceParent = Join-Path $evaluationRoot "results\service-runs"
New-Item -ItemType Directory -Path $serviceParent -Force | Out-Null
New-Item -ItemType Directory -Path $serviceRoot -Force | Out-Null
$resolvedServiceRoot = (Resolve-Path $serviceRoot).Path
if (-not $resolvedServiceRoot.StartsWith((Resolve-Path $serviceParent).Path, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Unsafe evaluation service directory: $resolvedServiceRoot"
}

$processFile = Join-Path $resolvedServiceRoot "service-processes.json"
if (Test-Path -LiteralPath $processFile) {
    throw "Service process file already exists: $processFile"
}

$uploadDir = Join-Path $resolvedServiceRoot "uploads"
$instanceDir = Join-Path $uploadDir "instances"
$logDir = Join-Path $resolvedServiceRoot "logs"
New-Item -ItemType Directory -Path $uploadDir, $instanceDir, $logDir -Force | Out-Null

$pythonExe = Join-Path $repoRoot ".venv\Scripts\python.exe"
$langgraphExe = Join-Path $repoRoot ".venv\Scripts\langgraph.exe"
if (-not (Test-Path -LiteralPath $pythonExe)) { throw "Missing virtualenv Python: $pythonExe" }
if (-not (Test-Path -LiteralPath $langgraphExe)) { throw "Missing LangGraph CLI: $langgraphExe" }

$env:UPLOAD_DIR = $uploadDir
$env:INSTANCE_UPLOAD_DIR = $instanceDir
$env:PYTHONUTF8 = "1"
$children = @()
try {
    $langgraphArgs = @(
        "dev", "--no-browser", "--no-reload", "--host", "127.0.0.1",
        "--port", "$LangGraphPort", "--config", (Join-Path $repoRoot "langgraph.json")
    )
    $langgraph = Start-Process -FilePath $langgraphExe -ArgumentList $langgraphArgs `
        -WorkingDirectory $repoRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logDir "langgraph.stdout.log") `
        -RedirectStandardError (Join-Path $logDir "langgraph.stderr.log")
    $children += $langgraph

    $apiArgs = @(
        "-m", "uvicorn", "src.api.app:app", "--host", "127.0.0.1", "--port", "$ApiPort"
    )
    $api = Start-Process -FilePath $pythonExe -ArgumentList $apiArgs `
        -WorkingDirectory (Join-Path $repoRoot "backend") -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logDir "api.stdout.log") `
        -RedirectStandardError (Join-Path $logDir "api.stderr.log")
    $children += $api

    $deadline = [DateTime]::UtcNow.AddSeconds(60)
    $apiReady = $false
    $langgraphReady = $false
    while ([DateTime]::UtcNow -lt $deadline -and (-not $apiReady -or -not $langgraphReady)) {
        Start-Sleep -Milliseconds 500
        if (-not $apiReady) {
            try {
                $response = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$ApiPort/health" -TimeoutSec 2
                $apiReady = $response.StatusCode -eq 200
            } catch { $apiReady = $false }
        }
        if (-not $langgraphReady) {
            try {
                $response = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$LangGraphPort/ok" -TimeoutSec 2
                $langgraphReady = $response.StatusCode -eq 200
            } catch { $langgraphReady = $false }
        }
        foreach ($child in $children) {
            if ($child.HasExited) { throw "Evaluation service process $($child.Id) exited during startup" }
        }
    }
    if (-not $apiReady -or -not $langgraphReady) {
        throw "Evaluation services did not become healthy within 60 seconds"
    }

    $records = @(
        [ordered]@{
            name = "langgraph"
            pid = $langgraph.Id
            expected_port = $LangGraphPort
            repository_path = $repoRoot
            command_line = "${langgraphExe} $($langgraphArgs -join ' ')"
        },
        [ordered]@{
            name = "fastapi"
            pid = $api.Id
            expected_port = $ApiPort
            repository_path = $repoRoot
            command_line = "${pythonExe} $($apiArgs -join ' ')"
        }
    )
    [ordered]@{
        schema_version = 1
        run_id = $RunId
        created_at = [DateTime]::UtcNow.ToString("o")
        upload_dir = $uploadDir
        instance_upload_dir = $instanceDir
        processes = $records
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $processFile -Encoding UTF8
    Write-Host "Evaluation services ready. Process record: $processFile"
} catch {
    foreach ($child in $children) {
        if (-not $child.HasExited) { Stop-Process -Id $child.Id -Force -ErrorAction SilentlyContinue }
    }
    throw
}
