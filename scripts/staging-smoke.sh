#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -ne 5 ]]; then
    echo "Usage: $0 COMPOSE_FILE ENV_FILE FRONTEND_URL BACKEND_URL AGENT_URL" >&2
    exit 2
fi

compose_file=$1
env_file=$2
frontend_url=${3%/}
backend_url=${4%/}
agent_url=${5%/}

compose=(docker compose --env-file "$env_file" -f "$compose_file")

check_http() {
    local label=$1
    local url=$2
    local attempt

    for attempt in {1..30}; do
        if curl --silent --show-error --fail --connect-timeout 3 --max-time 10 "$url" >/dev/null; then
            echo "PASS $label $url"
            return 0
        fi
        sleep 2
    done

    echo "FAIL $label $url" >&2
    return 1
}

"${compose[@]}" config --quiet

check_http "frontend health" "$frontend_url/healthz"
check_http "FastAPI through frontend proxy" "$frontend_url/api/health"
check_http "LangGraph through frontend proxy" "$frontend_url/langgraph/ok"
check_http "FastAPI health" "$backend_url/health"
check_http "LangGraph health" "$agent_url/ok"

running_services=$("${compose[@]}" ps --status running --services)
for service in backend agent frontend; do
    if ! grep -qx "$service" <<<"$running_services"; then
        echo "FAIL service is not running: $service" >&2
        "${compose[@]}" ps >&2
        exit 1
    fi
done
echo "PASS all application services are running"

# Verify the provider protocol and exact model from the agent's network
# namespace. This catches a host-only URL, wrong provider, or model typo that
# health endpoints cannot detect.
"${compose[@]}" exec -T agent python - <<'PY'
import json
import os
import urllib.request

provider = os.environ.get("LLM_PROVIDER", "").strip()
base_url = os.environ.get("LLM_BASE_URL", "").rstrip("/")
model = os.environ.get("AGENT_MODEL", "").strip()
api_key = os.environ.get("LLM_API_KEY", "").strip()

if not provider or not base_url or not model:
    raise SystemExit("LLM_PROVIDER, LLM_BASE_URL, and AGENT_MODEL must be configured")

if provider == "openai-compatible":
    endpoint = f"{base_url}/models"
elif provider == "ollama":
    endpoint = f"{base_url}/api/tags"
else:
    raise SystemExit(f"Unsupported smoke-test provider: {provider}")

headers = {"Accept": "application/json"}
if api_key:
    headers["Authorization"] = f"Bearer {api_key}"

request = urllib.request.Request(endpoint, headers=headers)
with urllib.request.urlopen(request, timeout=10) as response:
    payload = json.load(response)

if provider == "openai-compatible":
    available = {item.get("id") for item in payload.get("data", [])}
else:
    available = {item.get("name") for item in payload.get("models", [])}

if model not in available:
    raise SystemExit(
        f"Configured AGENT_MODEL {model!r} was not returned by {endpoint}; "
        f"available models: {sorted(item for item in available if item)}"
    )

print(f"PASS LLM provider={provider} model={model}")
PY
