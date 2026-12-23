"""vLLM throughput test on Kaggle T4 x2.

GPU 0 runs config A (as in the baseline runs), GPU 1 config B
(--model-impl vllm --generation-config vllm). Both get the same real
generation prompts at several concurrency levels; output length is fixed
(ignore_eos) so tokens/s compare directly. Writes /kaggle/working/speed.json.
"""
import json, os, subprocess, sys, time, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = json.loads(r'''__PROMPTS__''')
MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"
BASE = ["--dtype", "half", "--max-model-len", "16384", "--gpu-memory-utilization", "0.90", "--seed", "1"]
CONFIGS = {"A_default": [], "B_native": ["--model-impl", "vllm", "--generation-config", "vllm"]}
OUT = "/kaggle/working"

def log(m): print(f"[speed {time.strftime('%H:%M:%S')}] {m}", flush=True)

log("pip install vllm")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)

procs = {}
for gpu, (name, extra) in enumerate(CONFIGS.items()):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", MODEL, "--port", str(8000 + gpu), *BASE, *extra]
    procs[name] = (8000 + gpu, subprocess.Popen(cmd, env=env, stdout=open(f"{OUT}/vllm_{name}.log", "w"), stderr=subprocess.STDOUT))

def up(port):
    try:
        urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5); return True
    except Exception:
        return False

deadline = time.time() + 1500
ready = {}
while time.time() < deadline and len(ready) < len(procs):
    for name, (port, p) in procs.items():
        if name in ready: continue
        if p.poll() is not None: ready[name] = False; log(f"{name} exited rc={p.returncode}")
        elif up(port): ready[name] = True; log(f"{name} ready")
    time.sleep(10)

def one(port, prompt, max_tokens):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                       "temperature": 0.2, "top_p": 0.95, "ignore_eos": True}).encode()
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    t = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=1200).read())
    return r["usage"]["completion_tokens"], r["usage"]["prompt_tokens"], time.time() - t

def bench(name, port):
    rows = []
    for conc in [1, 4, 12, 32]:
        n = max(4, conc * 2) if conc > 1 else 3
        ps = [PROMPTS[i % len(PROMPTS)] for i in range(n)]
        t = time.time()
        with ThreadPoolExecutor(conc) as ex:
            res = list(ex.map(lambda p: one(port, p, 512), ps))
        wall = time.time() - t
        out = sum(r[0] for r in res)
        row = {"config": name, "concurrency": conc, "requests": n, "out_tokens": out, "wall_s": round(wall, 1),
               "agg_tok_s": round(out / wall, 1), "per_req_tok_s": round(sum(r[0] / r[2] for r in res) / n, 1)}
        log(json.dumps(row)); rows.append(row)
    return rows

results = {"ready": ready, "rows": []}
threads, lock = [], threading.Lock()
def run(name, port):
    try:
        rows = bench(name, port)
    except Exception as exc:
        rows = [{"config": name, "error": repr(exc)}]
    with lock: results["rows"].extend(rows)
for name, ok in ready.items():
    if ok:
        th = threading.Thread(target=run, args=(name, procs[name][0])); th.start(); threads.append(th)
for th in threads: th.join()
json.dump(results, open(f"{OUT}/speed.json", "w"), indent=2)
log("done")
for _, p in procs.values(): p.terminate()
