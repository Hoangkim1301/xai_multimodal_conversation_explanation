#!/usr/bin/env bash
# Fail unless every required workflow succeeded for the exact commit SHA.
# Usage: verify-required-workflows.sh <sha> <workflow-file>...
# Env: GH_TOKEN, GITHUB_REPOSITORY; optional WAIT_SECONDS (default 1200), POLL_SECONDS (default 20).
set -euo pipefail

sha="${1:?commit sha required}"
shift
[[ $# -gt 0 ]] || { echo "at least one workflow file required" >&2; exit 2; }

wait_seconds="${WAIT_SECONDS:-1200}"
poll_seconds="${POLL_SECONDS:-20}"
deadline=$((SECONDS + wait_seconds))

latest_run() {
    # Newest push-triggered run of the workflow for this exact SHA: "status conclusion url".
    gh api "repos/${GITHUB_REPOSITORY}/actions/workflows/$1/runs?head_sha=${sha}&event=push&per_page=20" \
        --jq '.workflow_runs | sort_by(.created_at) | last // empty | "\(.status) \(.conclusion // "none") \(.html_url)"'
}

status=0
for workflow in "$@"; do
    while true; do
        run="$(latest_run "${workflow}")"
        read -r run_status run_conclusion run_url <<<"${run:-missing none -}"
        if [[ "${run_status}" == "completed" ]]; then
            if [[ "${run_conclusion}" == "success" ]]; then
                echo "OK   ${workflow}: success (${run_url})"
            else
                echo "FAIL ${workflow}: ${run_conclusion} (${run_url})" >&2
                status=1
            fi
            break
        fi
        if (( SECONDS >= deadline )); then
            echo "FAIL ${workflow}: ${run_status} after ${wait_seconds}s for ${sha}" >&2
            status=1
            break
        fi
        echo "WAIT ${workflow}: ${run_status}; retrying in ${poll_seconds}s"
        sleep "${poll_seconds}"
    done
done
exit "${status}"
