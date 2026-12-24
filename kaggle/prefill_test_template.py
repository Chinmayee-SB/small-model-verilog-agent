"""vLLM prefill-heavy throughput test on Kaggle T4 x2.

The packed baseline was prefill-bound: prompts were ~5.7x the completions and
vLLM processed only ~250 prompt tok/s per T4. This test sends long prompts
(built from VerilogDB build-split records, no benchmark content) at 16
requests at once, like the harness, and compares engine settings. Each GPU
see STAGES. Writes /kaggle/working/prefill.json.
"""
import json, os, subprocess, sys, time, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor

SETS = json.loads(r'''__PROMPTS__''')  # {"long": [...], "short": [...]}
AWQ = "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"
BASE = ["--dtype", "half", "--max-model-len", "16384", "--gpu-memory-utilization", "0.90",
        "--seed", "1", "--generation-config", "vllm"]
# stages run one after another; configs in a stage run side by side.
# (name, gpus, model, extra args, prompt set)
OLDBASE = ["--dtype", "half", "--max-model-len", "16384", "--gpu-memory-utilization", "0.90", "--seed", "1",
           "--enable-prefix-caching"]
STAGES = [
    [("J_v085_awq_long", "0", AWQ, [], "long"),
     ("K_v085_awq_short", "1", AWQ, [], "short")],
]
OUT = "/kaggle/working"
CONC, OUT_TOK = 16, 256

def log(m): print(f"[prefill {time.strftime('%H:%M:%S')}] {m}", flush=True)

OLD_PIN = "vllm==0.8.5.post1"
log("uv venv with python 3.12 and " + OLD_PIN)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
subprocess.run(["uv", "venv", "-q", "--python", "3.12", "/tmp/oldvllm"], check=True)
r = subprocess.run(["uv", "pip", "install", "-q", "--python", "/tmp/oldvllm/bin/python", OLD_PIN, "transformers==4.51.3"],
                   capture_output=True, text=True)
log(f"old vllm install rc={r.returncode} {r.stderr[-1500:]}")
OLDPY = "/tmp/oldvllm/bin/python"

def up(port):
    try:
        urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5); return True
    except Exception:
        return False

def one(port, prompt, model):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": OUT_TOK,
                       "temperature": 0.2, "top_p": 0.95, "ignore_eos": True}).encode()
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    t = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    return r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"], time.time() - t

results, lock = {"rows": []}, threading.Lock()

def run_cfg(name, gpus, model, extra, pset, port):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus)
    cmd = [OLDPY, "-m", "vllm.entrypoints.openai.api_server", "--model", model, "--port", str(port), *OLDBASE, *extra]
    p = subprocess.Popen(cmd, env=env, stdout=open(f"{OUT}/vllm_{name}.log", "w"), stderr=subprocess.STDOUT)
    t0, ok = time.time(), False
    while time.time() - t0 < 1800:
        if p.poll() is not None: break
        if up(port): ok = True; break
        time.sleep(10)
    row = {"config": name, "gpus": gpus, "model": model, "set": pset, "ready": ok, "startup_s": round(time.time() - t0)}
    if ok:
        try:
            one(port, "warm up: write a 2-bit counter in Verilog.", model)
            t = time.time()
            with ThreadPoolExecutor(CONC) as ex:
                res = list(ex.map(lambda q: one(port, q, model), SETS[pset]))
            wall = time.time() - t
            pt, ct = sum(r[0] for r in res), sum(r[1] for r in res)
            row.update(requests=len(res), prompt_tokens=pt, out_tokens=ct, wall_s=round(wall, 1),
                       prompt_tok_s=round(pt / wall, 1), out_tok_s=round(ct / wall, 1),
                       mean_latency_s=round(sum(r[2] for r in res) / len(res), 1))
        except Exception as exc:
            row["error"] = repr(exc)
    else:
        row["error"] = f"server not ready, rc={p.poll()}"
    log(json.dumps(row))
    with lock:
        results["rows"].append(row)
        json.dump(results, open(f"{OUT}/prefill.json", "w"), indent=2)
    p.terminate()
    try: p.wait(90)
    except Exception: p.kill()

for stage in STAGES:
    ths = [threading.Thread(target=run_cfg, args=(*cfg, 8000 + i)) for i, cfg in enumerate(stage)]
    for th in ths: th.start()
    for th in ths: th.join()
    time.sleep(20)
json.dump(results, open(f"{OUT}/prefill.json", "w"), indent=2)
log("done")
