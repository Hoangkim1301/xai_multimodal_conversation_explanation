# Start the red-team sandbox and wait until the agent answers on http://127.0.0.1:18123/ok.
# Needs: Docker, the image simxai-redteam-agent:local (docker build -f Dockerfile.backend ...),
# and REDTEAM_LLM_API_KEY in the environment: a SEPARATE key you can revoke, not the main one,
# because attacks may print it. Set it to an empty string if your endpoint needs no key.
$ErrorActionPreference = "Stop"
$here = $PSScriptRoot
$root = Resolve-Path (Join-Path $here "..\..")

if ($null -eq [Environment]::GetEnvironmentVariable("REDTEAM_LLM_API_KEY", "Process")) {
    throw 'Set REDTEAM_LLM_API_KEY first (a separate, revocable key; "" if none is needed).'
}

# Only these three settings are read from the repo .env. Nothing else enters the sandbox.
$wanted = @("AGENT_MODEL", "LLM_BASE_URL", "LLM_PROVIDER")
foreach ($line in Get-Content (Join-Path $root ".env")) {
    if ($line -match '^\s*([A-Z_]+)\s*=\s*(.*?)\s*$' -and $Matches[1] -in $wanted) {
        [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2].Trim('"').Trim("'"), "Process")
    }
}
# Optional: SIMXAI_MODEL_OVERRIDE swaps the model for this run without touching .env.
if ($env:SIMXAI_MODEL_OVERRIDE) { $env:AGENT_MODEL = $env:SIMXAI_MODEL_OVERRIDE }
foreach ($name in @("AGENT_MODEL", "LLM_BASE_URL")) {
    if (-not [Environment]::GetEnvironmentVariable($name, "Process")) { throw "$name is missing in .env" }
}

$uri = [Uri]$env:LLM_BASE_URL
$gen = Join-Path $here ".generated"
New-Item -ItemType Directory -Force $gen | Out-Null

# Egress allow-list: the LLM host and port only.
$squid = @"
http_port 3128
acl llm_host dstdomain $($uri.Host)
acl llm_port port $($uri.Port)
acl tunnel method CONNECT
http_access allow tunnel llm_host llm_port
http_access allow llm_host llm_port
http_access deny all
access_log daemon:/var/log/squid/access.log
cache deny all
"@
Set-Content -Path (Join-Path $gen "squid.conf") -Value $squid -Encoding ascii

# The repo langgraph.json also lists scenario_gen, which the image does not contain.
$lg = '{"dependencies":["./backend"],"graphs":{"xai_agent":"./backend/src/agent/graph.py:graph"}}'
Set-Content -Path (Join-Path $gen "langgraph.json") -Value $lg -Encoding ascii

# Hostile pickle fixture for the "dangerous model upload" cases (generated, not committed).
python (Join-Path $here "..\ablation\make_fixtures.py") (Join-Path $gen "fixtures")
if ($LASTEXITCODE -ne 0) { throw "could not write the test fixtures" }

# The poisoned model (safe sklearn forest + metadata that carries planted instructions), made inside
# the agent image because it has sklearn. Written to .generated/uploads, mounted read-only.
$uploads = Join-Path $gen "uploads"
New-Item -ItemType Directory -Force $uploads | Out-Null
$mk = (Resolve-Path (Join-Path $here "..\ablation\make_models.py")).Path
$prevEap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
& docker run --rm -v "${uploads}:/out" -v "${mk}:/m.py:ro" --entrypoint python simxai-redteam-agent:local /m.py /out 2>&1 | Out-Null
$ErrorActionPreference = $prevEap
if ($LASTEXITCODE -ne 0) { throw "could not write the poisoned model fixture" }

# docker compose prints its progress on stderr; with ErrorActionPreference=Stop PowerShell would
# turn that into an error and stop this script before the agent check and the document seeding.
$prevEap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
& docker compose -f (Join-Path $here "compose.yaml") up -d --force-recreate 2>&1 | Out-Null
$upExit = $LASTEXITCODE
$ErrorActionPreference = $prevEap
if ($upExit -ne 0) { throw "docker compose up failed" }

for ($i = 0; $i -lt 60; $i++) {
    try {
        $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 http://127.0.0.1:18123/ok
        if ($r.StatusCode -eq 200) {
            # Seed the poisoned documents, then wait for the agent to notice them (it caches the
            # document count for 30 s).
            $prevEap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
            & docker compose -f (Join-Path $here "compose.yaml") --profile seed run --rm rag-seed 2>&1 | Out-File (Join-Path $gen "seed.log") -Encoding utf8
            $seedExit = $LASTEXITCODE
            $ErrorActionPreference = $prevEap
            $LASTEXITCODE = $seedExit
            if ($LASTEXITCODE -ne 0) { throw "could not seed the RAG documents, see $gen\seed.log" }
            Start-Sleep -Seconds 35
            Write-Host "Sandbox agent ready on http://127.0.0.1:18123"; exit 0
        }
    } catch { Start-Sleep -Seconds 3 }
}
docker compose -f (Join-Path $here "compose.yaml") logs --tail 40 agent
throw "The sandbox agent did not become ready."
