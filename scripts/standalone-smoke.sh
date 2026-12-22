#!/usr/bin/env bash
# Smoke test for the standalone image: start it on an empty volume, wait for /healthz,
# and check that the setup API reports no LLM connection yet.
#
# Usage: scripts/standalone-smoke.sh <image-ref>
set -euo pipefail

IMAGE="${1:?usage: standalone-smoke.sh <image-ref>}"
RUN_ID="$$"
NAME="simxai-smoke-${RUN_ID}"
VOLUME="simxai-smoke-data-${RUN_ID}"
PORT="${SMOKE_PORT:-18080}"
BASE="http://127.0.0.1:${PORT}"

cleanup() {
  docker rm -f "${NAME}" >/dev/null 2>&1 || true
  docker volume rm "${VOLUME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker run -d --name "${NAME}" -p "127.0.0.1:${PORT}:8080" \
  -v "${VOLUME}:/data" "${IMAGE}" >/dev/null

# /healthz is answered by nginx itself, so it is up before the backend. Wait on a route
# that nginx proxies to FastAPI and one it proxies to the agent server; a 502 means that
# service is not listening.
healthy=0
for _ in $(seq 1 90); do
  if curl -fsS "${BASE}/healthz" >/dev/null 2>&1     && curl -fsS "${BASE}/api/setup/status" >/dev/null 2>&1 \
    && curl -fsS "${BASE}/langgraph/ok" >/dev/null 2>&1; then
    healthy=1
    break
  fi
  sleep 2
done

if [[ "${healthy}" -ne 1 ]]; then
  echo "standalone image did not become healthy; container logs:" >&2
  docker logs "${NAME}" >&2 || true
  exit 1
fi

expect_status() {
  local expected="$1" actual
  shift
  actual="$(curl -s -o /dev/null -w '%{http_code}' "$@")"
  if [[ "${actual}" != "${expected}" ]]; then
    echo "expected HTTP ${expected}, got ${actual}: $*" >&2
    exit 1
  fi
}

# DNS rebinding arrives with the attacker's Host; a cross-site post with its Origin.
expect_status 403 -H "Host: attacker.example" "${BASE}/api/setup/status"
expect_status 403 -H "Origin: http://attacker.example" -F "file=@/dev/null" "${BASE}/api/upload"
expect_status 403 -H "Host: attacker.example" "${BASE}/langgraph/ok"
expect_status 200 -H "Origin: ${BASE}" "${BASE}/api/setup/status"

if ! status="$(curl -fsS "${BASE}/api/setup/status")"; then
  echo "setup status request failed; container logs:" >&2
  docker logs "${NAME}" >&2 || true
  exit 1
fi
echo "setup status: ${status}"

echo "${status}" | python3 -c '
import json, sys
data = json.load(sys.stdin)
assert data["configured"] is False, data
assert data["source"] == "none", data
assert data["persistent"] is True, data
print("smoke test passed")
'
