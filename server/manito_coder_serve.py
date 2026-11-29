#!/usr/bin/env python3
"""ONE process that runs the MANITO engine (loom-serve, GPU) and the API server (server/manito_api.py) together - the
shape a service manager needs: it starts one command, waits for GET /health, and stops it with SIGTERM.

  python3 -I server/manito_coder_serve.py --port 8813 [--package build/serve/s2c96k] [--engine-port 8092]

- starts the engine as its own child (RAM-capped through tools/memrun.sh), waits until it answers, then starts the API
  server as a second child on --port;
- SIGTERM / SIGINT / the death of either child stops BOTH children (only these two, by their own handles) and exits;
- watches the kernel log: a GPU error (ring timeout / page fault) since the start stops everything, leaves build/GPU_STOP
  and exits with status 3; refuses to start while build/GPU_STOP exists or another loom-serve / llama-server is running.
Nothing is installed."""
import argparse, os, signal, subprocess, sys, time, urllib.request
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8813); ap.add_argument("--engine-port", type=int, default=8092)
ap.add_argument("--package", default=""); ap.add_argument("--ram-limit", default="18G"); ap.add_argument("--ready-timeout", type=float, default=180.0)
a, extra = ap.parse_known_args()          # unknown arguments go to the API server (e.g. --chunk-tokens)
os.chdir(ROOT)
pkg = a.package or subprocess.run(["engine/packages.sh", "default"], capture_output=True, text=True).stdout.strip() or "build/serve/s2c96k"
start_stamp = time.strftime("%Y-%m-%d %H:%M:%S")
children = []

def say(text): print(f"[manito-coder-serve] {text}", flush=True)

def gpu_error():
    r = subprocess.run(f"journalctl -k --since '{start_stamp}' --no-pager | grep -iE 'ring gfx.*timeout|page fault' | head -2", shell=True, capture_output=True, text=True)
    return r.stdout.strip()

def stop_children():
    for p in reversed(children):            # API first, then the engine; own children only
        if p.poll() is None: p.terminate()
    deadline = time.time() + 25
    for p in children:
        try: p.wait(timeout=max(0.1, deadline - time.time()))
        except subprocess.TimeoutExpired: p.kill(); p.wait(timeout=10)

def leave(code, why):
    say(why); stop_children(); sys.exit(code)

signal.signal(signal.SIGTERM, lambda *_: leave(0, "stop requested (SIGTERM)"))
signal.signal(signal.SIGINT, lambda *_: leave(0, "stop requested (SIGINT)"))
if os.path.exists("build/GPU_STOP"): say("build/GPU_STOP exists (a GPU problem was seen earlier): not starting"); sys.exit(1)
busy = subprocess.run("ps -u \"$(id -un)\" -o comm= | grep -xE 'loom-serve|llama-server'", shell=True, capture_output=True, text=True).stdout.split()
if busy: say(f"already running: {', '.join(sorted(set(busy)))} - not starting (the GPU holds one model at a time)"); sys.exit(1)
if not os.path.exists(f"{pkg}/manito_linked.loom"): say(f"engine package {pkg} is not built (engine/packages.sh build <name>)"); sys.exit(1)
os.makedirs("build/api", exist_ok=True)
say(f"engine package {pkg}; engine on 127.0.0.1:{a.engine_port}, API on 127.0.0.1:{a.port}")
# Device memory: by default an elastic pool with a hard budget (LOOM_MEMORY_BYTES).  LOOM_POOL_ARGS replaces those flags, e.g.
# "--pool_backing=fixed": every buffer is allocated at its exact size when the model loads (measured 2026-11-21: 304 MiB less VRAM
# for the 96K package, same speed; a model that does not fit fails at load instead of later).
pool_args = os.environ["LOOM_POOL_ARGS"].split() if os.environ.get("LOOM_POOL_ARGS") else ["--memory_bytes=" + os.environ.get("LOOM_MEMORY_BYTES", "15000000000"), "--state_slab_bytes=" + os.environ.get("LOOM_STATE_SLAB", "64mib"), "--weight_slab_bytes=64mib"]
children.append(subprocess.Popen(["tools/memrun.sh", a.ram_limit, "third_party/loom-venv/bin/loom-serve", f"--model={pkg}", "--device=amdgpu://?completion_spin_ns=4294967295",
                                  *pool_args, "--parameter_mode=preload", f"--listen=127.0.0.1:{a.engine_port}"],
                                 stdout=open("build/api/engine.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
def answers(url, needle=b""):
    try:
        with urllib.request.urlopen(url, timeout=2) as r: return needle in r.read()
    except Exception: return False
t0 = time.time()
while not answers(f"http://127.0.0.1:{a.engine_port}/v1/models", b'"manito"'):
    if children[0].poll() is not None: leave(1, f"the engine ended while starting (exit {children[0].returncode}); see build/api/engine.log")
    if time.time() - t0 > a.ready_timeout: leave(1, "the engine did not become ready in time")
    e = gpu_error()
    if e: open("build/GPU_STOP", "w").write(e + "\n"); leave(3, "GPU ERROR in the kernel log: " + e[:200])
    time.sleep(0.5)
say(f"engine ready after {time.time() - t0:.1f} s")
children.append(subprocess.Popen([sys.executable, "-I", "server/manito_api.py", "--package", pkg, "--engine-url", f"http://127.0.0.1:{a.engine_port}", "--port", str(a.port)] + extra,
                                 stdout=open("build/api/api.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
t1 = time.time()
while not answers(f"http://127.0.0.1:{a.port}/health"):
    if children[1].poll() is not None: leave(1, "the API server ended while starting; see build/api/api.log")
    if time.time() - t1 > 60: leave(1, "the API server did not become ready in time")
    time.sleep(0.3)
say(f"ready: http://127.0.0.1:{a.port}/v1")
while True:
    time.sleep(2)
    for name, p in zip(("engine", "API server"), children):
        if p.poll() is not None: leave(1, f"the {name} ended (exit {p.returncode}); stopping the other one")
    e = gpu_error()
    if e: open("build/GPU_STOP", "w").write(e + "\n"); leave(3, "GPU ERROR in the kernel log: " + e[:200])
