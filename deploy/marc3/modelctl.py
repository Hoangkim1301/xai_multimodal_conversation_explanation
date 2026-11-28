#!/usr/bin/env python3
"""Model controller for the single-GPU SIMXAI deployment on MaRC3.

Owns the vLLM process. One A100 80GB cannot hold two of these models at once,
so switching means: stop vLLM, free the GPU, start vLLM with the other model,
wait until it is healthy, then publish the new model in ACTIVE_MODEL_FILE. The
backend and agent read that file on every request, so they need no restart.

Runs on the host (it must start apptainer), listens on 127.0.0.1 only and is
reached through nginx at /modelctl/, which adds the shared token header.
Python 3.6 compatible (the MaRC3 system python) and standard library only.

Endpoints:
  GET  /status            -> registry, active model, state, error
  POST /select {"id":..}  -> start a switch (202), 200 if already active
  GET  /healthz           -> liveness (no token)
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

LOCK = threading.Lock()
STATE = {
    "state": "idle",  # idle | loading | ready | error
    "active": None,  # model id currently served and published
    "target": None,  # model id being loaded
    "error": None,
    "since": time.time(),
}
PROC = {"popen": None}
CFG = {}


def log(message):
    sys.stderr.write("[modelctl %s] %s\n" % (time.strftime("%H:%M:%S"), message))
    sys.stderr.flush()


def load_registry(path):
    with open(path, encoding="utf-8") as handle:
        models = json.load(handle)["models"]
    return {entry["id"]: entry for entry in models}


def set_state(**changes):
    with LOCK:
        STATE.update(changes)
        STATE["since"] = time.time()


def write_active(entry):
    """Atomically publish the active model for the backend and agent."""
    path = CFG["active_file"]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump({"id": entry["id"], "served_name": entry["served_name"]}, handle)
    os.replace(tmp, path)


def clear_active():
    try:
        os.remove(CFG["active_file"])
    except OSError:
        pass


def stop_vllm():
    popen = PROC["popen"]
    PROC["popen"] = None
    if popen is None or popen.poll() is not None:
        return
    log("stopping vLLM (pid %d)" % popen.pid)
    for sig, wait in ((signal.SIGTERM, 40), (signal.SIGKILL, 20)):
        try:
            os.killpg(popen.pid, sig)
        except OSError:
            return
        deadline = time.time() + wait
        while time.time() < deadline:
            if popen.poll() is not None:
                time.sleep(5)  # let the driver release GPU memory
                return
            time.sleep(1)


def vllm_command(entry):
    return (
        [
            "apptainer", "exec", "--nv", "--cleanenv",
            "--bind", "%s/models:/models" % CFG["base"],
            "--env", "HF_HOME=/models,HF_HUB_CACHE=/models/hub,HF_HUB_OFFLINE=1",
            "--env", "VLLM_CACHE_ROOT=%(t)s/vllm,XDG_CACHE_HOME=%(t)s/cache,"
                     "TRITON_CACHE_DIR=%(t)s/triton" % {"t": CFG["node_tmp"]},
            CFG["vllm_sif"],
            "vllm", "serve", entry["model"],
            "--served-model-name", entry["served_name"],
            "--host", "127.0.0.1", "--port", str(CFG["vllm_port"]),
            "--api-key", CFG["api_key"],
            "--max-model-len", str(entry["max_model_len"]),
            "--gpu-memory-utilization", str(entry.get("gpu_memory_utilization", 0.92)),
        ]
        + list(entry.get("vllm_args", []))
    )


def vllm_healthy():
    try:
        url = "http://127.0.0.1:%d/health" % CFG["vllm_port"]
        return urllib.request.urlopen(url, timeout=3).status == 200
    except Exception:
        return False


def start_vllm(entry):
    log_path = os.path.join(CFG["run_dir"], "vllm-%s.log" % entry["id"])
    log("starting vLLM for %s -> %s" % (entry["id"], log_path))
    with open(log_path, "ab") as out:
        PROC["popen"] = subprocess.Popen(
            vllm_command(entry),
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # own process group so the whole tree can be killed
        )
    deadline = time.time() + CFG["load_timeout"]
    while time.time() < deadline:
        if PROC["popen"].poll() is not None:
            raise RuntimeError("vLLM exited during startup; see %s" % log_path)
        if vllm_healthy():
            return
        time.sleep(5)
    raise RuntimeError("vLLM not healthy after %ds; see %s" % (CFG["load_timeout"], log_path))


def switch_to(model_id):
    entry = CFG["registry"][model_id]
    previous = STATE["active"]
    try:
        clear_active()  # the app falls back to AGENT_MODEL, never to a dead model
        stop_vllm()
        start_vllm(entry)
        write_active(entry)
        set_state(state="ready", active=model_id, target=None, error=None)
        log("ready: %s" % model_id)
    except Exception as exc:  # noqa: BLE001 - report any failure to the UI
        log("switch to %s failed: %s" % (model_id, exc))
        stop_vllm()
        set_state(
            state="error",
            active=None,
            target=None,
            error="Could not load %s: %s (previously %s)" % (entry["label"], exc, previous),
        )


def begin_switch(model_id):
    with LOCK:
        if STATE["state"] == "loading":
            return 409, {"error": "A model switch is already in progress."}
        if CFG.get("registry_path"):
            try:
                CFG["registry"] = load_registry(CFG["registry_path"])
            except Exception:
                pass
        if model_id not in CFG["registry"]:
            return 404, {"error": "Unknown model: %s" % model_id}
        if STATE["state"] == "ready" and STATE["active"] == model_id:
            return 200, snapshot_locked()
        STATE.update(state="loading", target=model_id, error=None, since=time.time())
    threading.Thread(target=switch_to, args=(model_id,), daemon=True).start()
    return 202, snapshot()


def snapshot_locked():
    return {
        "state": STATE["state"],
        "active": STATE["active"],
        "target": STATE["target"],
        "error": STATE["error"],
        "elapsed_seconds": int(time.time() - STATE["since"]),
        "models": [
            {k: m[k] for k in ("id", "label", "description")}
            for m in CFG["registry"].values()
        ],
    }


def snapshot():
    with LOCK:
        return snapshot_locked()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quiet access log
        pass

    def _send(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        return self.headers.get("X-Modelctl-Token") == CFG["token"]

    def do_GET(self):
        if self.path == "/healthz":
            return self._send(200, {"ok": True})
        if not self._authorized():
            return self._send(403, {"error": "forbidden"})
        if self.path in ("/status", "/models"):
            return self._send(200, snapshot())
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._authorized():
            return self._send(403, {"error": "forbidden"})
        if self.path != "/select":
            return self._send(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            model_id = json.loads(self.rfile.read(length) or b"{}").get("id")
        except (ValueError, AttributeError):
            return self._send(400, {"error": "invalid JSON"})
        status, payload = begin_switch(model_id)
        self._send(status, payload)


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", required=True)
    parser.add_argument("--default", required=True, help="model id loaded at startup")
    parser.add_argument("--base", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--node-tmp", required=True)
    parser.add_argument("--vllm-sif", required=True)
    parser.add_argument("--active-file", required=True)
    parser.add_argument("--api-key-file", required=True)
    parser.add_argument("--vllm-port", type=int, default=18000)
    parser.add_argument("--port", type=int, default=18002)
    parser.add_argument("--load-timeout", type=int, default=1800)
    args = parser.parse_args()

    with open(args.api_key_file, encoding="utf-8") as handle:
        key = handle.read().strip()
    CFG.update(
        registry=load_registry(args.registry), registry_path=args.registry,
        base=args.base, run_dir=args.run_dir,
        node_tmp=args.node_tmp, vllm_sif=args.vllm_sif, active_file=args.active_file,
        vllm_port=args.vllm_port, load_timeout=args.load_timeout,
        api_key=key, token=key,  # nginx sends the same secret as X-Modelctl-Token
    )
    if args.default not in CFG["registry"]:
        sys.exit("unknown default model %s" % args.default)

    def shutdown(*_):
        stop_vllm()
        os._exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    server = Server(("127.0.0.1", args.port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log("listening on 127.0.0.1:%d" % args.port)

    begin_switch(args.default)
    while True:  # exit if vLLM dies so the job's supervisor notices
        time.sleep(5)
        popen = PROC["popen"]
        if STATE["state"] == "ready" and popen is not None and popen.poll() is not None:
            set_state(state="error", active=None, error="vLLM exited unexpectedly")
            clear_active()


if __name__ == "__main__":
    main()
