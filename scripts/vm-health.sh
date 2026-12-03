#!/usr/bin/env bash
# Quick health check for the SIMXAI VM deployment. Run on the VM:
#   bash ~/simxai/vm-health.sh
#   bash ~/simxai/vm-health.sh --containers-only   # skip host resources and the LLM check (CD gate)
# Prints one line per check and exits 1 if any check fails. Never prints secrets.
set -u

ENV_FILE="${ENV_FILE:-/opt/simxai/simxai.env}"
COMPOSE_FILE="${COMPOSE_FILE:-$HOME/simxai/compose.yaml}"
fail=0
containers_only=0
[ "${1:-}" = "--containers-only" ] && containers_only=1

ok() { printf 'OK    %s\n' "$1"; }
bad() { printf 'FAIL  %s\n' "$1"; fail=1; }

dc() { docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" "$@"; }

# 1. Every service is running and healthy (the gateway only reports healthy while Slack's
#    connection is up and the LangGraph server answers).
for svc in agent backend frontend slack-gateway; do
    status="$(dc ps --format '{{.Status}}' "$svc" 2>/dev/null | head -1)"
    case "$status" in
        *"(healthy)"*) ok "$svc: $status" ;;
        "") bad "$svc: not running" ;;
        *) bad "$svc: $status" ;;
    esac
done

# 2. Memory, swap and disk headroom.
if [ "$containers_only" -eq 0 ]; then
avail_mb="$(free -m | awk '/^Mem:/ {print $7}')"
swap_used_mb="$(free -m | awk '/^Swap:/ {print $3}')"
disk_pct="$(df --output=pcent / | tail -1 | tr -dc '0-9')"
[ "${avail_mb:-0}" -ge 400 ] && ok "memory available: ${avail_mb} MB" || bad "memory available only ${avail_mb} MB"
[ "${swap_used_mb:-0}" -le 1024 ] && ok "swap used: ${swap_used_mb} MB" || bad "swap used ${swap_used_mb} MB (RAM too small?)"
[ "${disk_pct:-100}" -le 85 ] && ok "disk used: ${disk_pct}%" || bad "disk used ${disk_pct}%"

# 3. The LLM endpoint answers (any HTTP status means reachable; the key is not sent).
llm_url="$(grep -E '^LLM_BASE_URL=' "$ENV_FILE" | cut -d= -f2- | tr -d '\r')"
if [ -n "$llm_url" ]; then
    code="$(curl -sS -m 10 -o /dev/null -w '%{http_code}' "$llm_url/models" 2>/dev/null || echo 000)"
    [ "$code" != "000" ] && ok "LLM endpoint reachable (HTTP $code)" || bad "LLM endpoint unreachable"
fi
fi

# 4. Containers that restarted since start suggest a crash loop.
restarts="$(docker inspect -f '{{.Name}} {{.RestartCount}}' $(dc ps -q) 2>/dev/null | awk '$2>0')"
[ -z "$restarts" ] && ok "no container restarts" || bad "restarts: $restarts"

# 5. Recent gateway errors (counts only).
errs="$(dc logs --since 1h slack-gateway 2>&1 | grep -ciE 'error|traceback')"
[ "${errs:-0}" -eq 0 ] && ok "no gateway errors in the last hour" || bad "gateway log has $errs error lines in the last hour"

exit "$fail"
