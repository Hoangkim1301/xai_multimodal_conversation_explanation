#!/bin/bash
# SIMXAI on a MaRC3 GPU node with a switchable LLM: backend + agent + frontend
# plus modelctl.py, which owns vLLM and swaps models on request from the UI.
# Run inside a Slurm allocation with one A100 80GB (see simxai.sbatch).
# DEFAULT_MODEL (an id from models.json) is loaded at startup.
set -euo pipefail

BASE=${SIMXAI_BASE:-/masc_shared/in_fb_12/ag_bach/simxai}
REPO=${SIMXAI_REPO:-$(cd "$(dirname "$0")/../.." && pwd)}
DEPLOY_DIR=$REPO/deploy/marc3

BACKEND_SIF=${BACKEND_SIF:-$BASE/sif/simxai-backend.sif}
FRONTEND_SIF=${FRONTEND_SIF:-$BASE/sif/simxai-frontend.sif}
VLLM_SIF=${VLLM_SIF:-$BASE/sif/vllm-v0.30.0.sif}
DEFAULT_MODEL=${DEFAULT_MODEL:-qwen38-27b-fp8}

# High ports: the node is shared with other users' jobs.
VLLM_PORT=${VLLM_PORT:-18000}
BACKEND_PORT=${BACKEND_PORT:-18001}
AGENT_PORT=${AGENT_PORT:-18123}
CTL_PORT=${CTL_PORT:-18002}
FRONTEND_PORT=${FRONTEND_PORT:-15173}

RUN_DIR=$BASE/logs/run-${SLURM_JOB_ID:-manual}-$(date +%Y%m%d-%H%M%S)
NODE_TMP=/tmp/$USER-simxai-${SLURM_JOB_ID:-manual}
ACTIVE_DIR=$BASE/data/active
mkdir -p "$RUN_DIR" "$NODE_TMP/nginx-cache" "$NODE_TMP/nginx-run" "$BASE/data/uploads" "$BASE/data/langgraph" "$ACTIVE_DIR"
rm -f "$ACTIVE_DIR/active_model.json"

KEY_FILE=$BASE/.vllm_api_key
if [ ! -s "$KEY_FILE" ]; then
    (umask 077; head -c 24 /dev/urandom | base64 | tr -d '/+=' > "$KEY_FILE")
fi
VLLM_API_KEY=$(cat "$KEY_FILE")

# Browser login for the frontend. Change it with:
#   printf 'USER:%s\n' "$(openssl passwd -apr1 'NEW_PASSWORD')" > $BASE/.htpasswd
HTPASSWD=$BASE/.htpasswd
if [ ! -s "$HTPASSWD" ]; then
    PASSWORD=$(head -c 12 /dev/urandom | base64 | tr -d '/+=')
    (umask 077
     printf 'simxai:%s\n' "$(openssl passwd -apr1 "$PASSWORD")" > "$HTPASSWD"
     printf 'simxai:%s\n' "$PASSWORD" > "$BASE/.htpasswd.plain")
    echo "Created login simxai / see $BASE/.htpasswd.plain"
fi

# nginx.conf contains the controller token, so keep it private.
(umask 077
 sed -e "s/__FRONTEND_PORT__/$FRONTEND_PORT/" \
     -e "s/__BACKEND_PORT__/$BACKEND_PORT/" \
     -e "s/__AGENT_PORT__/$AGENT_PORT/" \
     -e "s/__CTL_PORT__/$CTL_PORT/" \
     -e "s/__CTL_TOKEN__/$VLLM_API_KEY/" \
     "$DEPLOY_DIR/nginx-switchable.conf.template" > "$RUN_DIR/nginx.conf")

PIDS=()
cleanup() {
    echo "Stopping SIMXAI services..."
    for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait
}
trap cleanup EXIT INT TERM

wait_for() {  # name url timeout_seconds pid
    local name=$1 url=$2 timeout=$3 pid=$4 waited=0
    until curl -fs -o /dev/null "$url"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "ERROR: $name exited during startup; see $RUN_DIR/$name.log" >&2
            exit 1
        fi
        if [ "$waited" -ge "$timeout" ]; then
            echo "ERROR: $name not healthy after ${timeout}s; see $RUN_DIR/$name.log" >&2
            exit 1
        fi
        sleep 5; waited=$((waited + 5))
    done
    echo "$name is up ($url)"
}

# LLM_BASE_URL is fixed; the served model name comes from ACTIVE_MODEL_FILE,
# which modelctl.py rewrites after every switch. AGENT_MODEL is only the
# fallback while no model is loaded.
VCECE_ENV="VCECE_VARIANT=v_cece_vlm"
AGENT_EXTRA_ARGS=()
if [ -d "$BASE/models/vcece/stable-diffusion-inpainting" ]; then
    VCECE_ENV="$VCECE_ENV,VCECE_DIFFUSION_MODEL=/models/vcece/stable-diffusion-inpainting,VCECE_GROUNDING_DINO_MODEL=/models/vcece/grounding-dino-base,VCECE_SAM_MODEL=/models/vcece/sam-vit-base,VCECE_DEVICE=cuda,VCECE_LOCAL_FILES_ONLY=true"
    AGENT_EXTRA_ARGS=(--nv --bind "$BASE/models:/models:ro")
fi
PATCH_DIR="$REPO/patches"
BACKEND_PATCH_ARGS=()
FRONTEND_PATCH_ARGS=()
if [ -f "$PATCH_DIR/instance_store.py" ]; then
    BACKEND_PATCH_ARGS+=(--bind "$PATCH_DIR/instance_store.py:/app/backend/src/models/instance_store.py:ro")
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/instance_store.py:/app/backend/src/models/instance_store.py:ro")
fi
if [ -f "$PATCH_DIR/instance.py" ]; then
    BACKEND_PATCH_ARGS+=(--bind "$PATCH_DIR/instance.py:/app/backend/src/api/routes/instance.py:ro")
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/instance.py:/app/backend/src/api/routes/instance.py:ro")
fi
if [ -f "$PATCH_DIR/message_utils.py" ]; then
    BACKEND_PATCH_ARGS+=(--bind "$PATCH_DIR/message_utils.py:/app/backend/src/agent/message_utils.py:ro")
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/message_utils.py:/app/backend/src/agent/message_utils.py:ro")
fi
if [ -f "$PATCH_DIR/settings.py" ]; then
    BACKEND_PATCH_ARGS+=(--bind "$PATCH_DIR/settings.py:/app/backend/src/config/settings.py:ro")
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/settings.py:/app/backend/src/config/settings.py:ro")
fi
if [ -d "$PATCH_DIR/frontend-dist" ]; then
    FRONTEND_PATCH_ARGS+=(--bind "$PATCH_DIR/frontend-dist:/usr/share/nginx/html:ro")
fi
if [ -f "$PATCH_DIR/gefa.py" ]; then
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/gefa.py:/app/backend/src/xai/gefa.py:ro")
fi
if [ -f "$PATCH_DIR/integrated_gradients.py" ]; then
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/integrated_gradients.py:/app/backend/src/xai/integrated_gradients.py:ro")
fi
if [ -f "$PATCH_DIR/image.py" ]; then
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/image.py:/app/backend/src/xai/image.py:ro")
fi
if [ -f "$PATCH_DIR/vcece.py" ]; then
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/vcece.py:/app/backend/src/xai/vcece.py:ro")
fi
if [ -f "$PATCH_DIR/middleware.py" ]; then
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/middleware.py:/app/backend/src/agent/middleware.py:ro")
fi
if [ -f "$PATCH_DIR/thread_context.py" ]; then
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/thread_context.py:/app/backend/src/agent/thread_context.py:ro")
fi
if [ -f "$PATCH_DIR/prompts.py" ]; then
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/prompts.py:/app/backend/src/config/prompts.py:ro")
fi
if [ -f "$PATCH_DIR/local_expl_tool.py" ]; then
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/local_expl_tool.py:/app/backend/src/agent/tools/local_expl/tool.py:ro")
fi
if [ -f "$PATCH_DIR/why_not_tool.py" ]; then
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/why_not_tool.py:/app/backend/src/agent/tools/why_not/tool.py:ro")
fi
if [ -f "$PATCH_DIR/how_to_be_tool.py" ]; then
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/how_to_be_tool.py:/app/backend/src/agent/tools/how_to_be/tool.py:ro")
fi
if [ -f "$PATCH_DIR/how_to_be_tool.py" ]; then
    AGENT_EXTRA_ARGS+=(--bind "$PATCH_DIR/how_to_be_tool.py:/app/backend/src/agent/tools/how_to_be/tool.py:ro")
fi
APP_ENV="LLM_PROVIDER=openai-compatible,LLM_BASE_URL=http://127.0.0.1:$VLLM_PORT/v1,LLM_API_KEY=$VLLM_API_KEY,AGENT_MODEL=none-loaded,ACTIVE_MODEL_FILE=/app/active/active_model.json,UPLOAD_DIR=/app/uploads,NO_PROXY=127.0.0.1,no_proxy=127.0.0.1,$VCECE_ENV"

echo "Starting model controller on :$CTL_PORT (default model: $DEFAULT_MODEL) ..."
python3 "$DEPLOY_DIR/modelctl.py" \
    --registry "$DEPLOY_DIR/models.json" --default "$DEFAULT_MODEL" \
    --base "$BASE" --run-dir "$RUN_DIR" --node-tmp "$NODE_TMP" \
    --vllm-sif "$VLLM_SIF" --active-file "$ACTIVE_DIR/active_model.json" \
    --api-key-file "$KEY_FILE" --vllm-port "$VLLM_PORT" --port "$CTL_PORT" \
    > "$RUN_DIR/modelctl.log" 2>&1 &
CTL_PID=$!; PIDS+=("$CTL_PID")

# App images are built from GitHub main by other users: --containall keeps
# them away from $HOME (SSH keys) and host /tmp; only explicit binds are visible.
echo "Starting backend on :$BACKEND_PORT ..."
apptainer exec --containall --writable-tmpfs --pwd /app \
    "${BACKEND_PATCH_ARGS[@]}" \
    --bind "$BASE/data/uploads:/app/uploads" \
    --bind "$ACTIVE_DIR:/app/active:ro" \
    --env "$APP_ENV" \
    --env 'CORS_ORIGINS=["http://localhost:5173"]' \
    "$BACKEND_SIF" \
    python -m uvicorn src.api.app:app --host 127.0.0.1 --port "$BACKEND_PORT" \
    > "$RUN_DIR/backend.log" 2>&1 &
BACKEND_PID=$!; PIDS+=("$BACKEND_PID")

echo "Starting agent on :$AGENT_PORT ..."
apptainer exec --containall --writable-tmpfs --pwd /app \
    "${AGENT_EXTRA_ARGS[@]}" \
    --bind "$BASE/data/uploads:/app/uploads" \
    --bind "$BASE/data/langgraph:/app/.langgraph_api" \
    --bind "$ACTIVE_DIR:/app/active:ro" \
    --env "$APP_ENV" \
    --env "LANGGRAPH_DISABLE_FILE_PERSISTENCE=false" \
    "$BACKEND_SIF" \
    python -m langgraph_api.cli --host 127.0.0.1 --port "$AGENT_PORT" \
        --no-reload --config /app/langgraph.json --runtime-edition inmem \
    > "$RUN_DIR/agent.log" 2>&1 &
AGENT_PID=$!; PIDS+=("$AGENT_PID")

echo "Starting frontend on :$FRONTEND_PORT ..."
apptainer exec --containall --writable-tmpfs \
    "${FRONTEND_PATCH_ARGS[@]}" \
    --bind "$NODE_TMP/nginx-cache:/var/cache/nginx" \
    --bind "$NODE_TMP/nginx-run:/var/run" \
    --bind "$RUN_DIR/nginx.conf:/etc/nginx/conf.d/default.conf:ro" \
    --bind "$HTPASSWD:/etc/nginx/simxai.htpasswd:ro" \
    "$FRONTEND_SIF" \
    nginx -g 'daemon off;' \
    > "$RUN_DIR/frontend.log" 2>&1 &
FRONTEND_PID=$!; PIDS+=("$FRONTEND_PID")

wait_for modelctl "http://127.0.0.1:$CTL_PORT/healthz" 60 "$CTL_PID"
wait_for backend "http://127.0.0.1:$BACKEND_PORT/health" 180 "$BACKEND_PID"
wait_for agent "http://127.0.0.1:$AGENT_PORT/ok" 300 "$AGENT_PID"
wait_for frontend "http://127.0.0.1:$FRONTEND_PORT/healthz" 60 "$FRONTEND_PID"
wait_for vllm "http://127.0.0.1:$VLLM_PORT/health" 1800 "$CTL_PID"

cat <<EOF

SIMXAI is running on $(hostname) (logs: $RUN_DIR)
Models can be switched from the header of the web UI.
From your PC, open a tunnel and browse to http://localhost:5173 :
  ssh -NT -L 0.0.0.0:5173:127.0.0.1:$FRONTEND_PORT $(hostname)
EOF

# Exit (and stop everything) as soon as any service dies. vLLM is owned by the
# controller, which stops vLLM itself when it receives SIGTERM.
wait -n
echo "A service exited; see logs in $RUN_DIR" >&2
exit 1
