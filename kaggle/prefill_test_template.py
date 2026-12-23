"""vLLM prefill-heavy throughput test on Kaggle T4 x2.

The packed baseline was prefill-bound: prompts were ~5.7x the completions and
vLLM processed only ~250 prompt tok/s per T4. This test sends long prompts
(built from VerilogDB build-split records, no benchmark content) at 16
requests at once, like the harness, and compares engine settings. Each GPU
runs its configs one after another. Writes /kaggle/working/prefill.json.
"""
import json, os, subprocess, sys, time, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor

PROMPTS = json.loads(r'''__PROMPTS__''')
MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct-AWQ"
BASE = ["--dtype", "half", "--max-model-len", "16384", "--gpu-memory-utilization", "0.90",
        "--seed", "1", "--generation-config", "vllm"]
PLAN = {  # gpu -> configs run in order
    0: {"A_base": [], "C_batch8k": ["--max-num-batched-tokens", "8192"]},
    1: {"E_awq_kernel": ["--quantization", "awq"],
        "F_awq_batch8k": ["--quantization", "awq", "--max-num-batched-tokens", "8192"]},
}
OUT = "/kaggle/working"
CONC, OUT_TOK = 16, 256

def log(m): print(f"[prefill {time.strftime('%H:%M:%S')}] {m}", flush=True)

log("pip install vllm")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)

def up(port):
    try:
        urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5); return True
    except Exception:
        return False

def one(port, prompt):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": OUT_TOK,
                       "temperature": 0.2, "top_p": 0.95, "ignore_eos": True}).encode()
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    t = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    return r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"], time.time() - t

results, lock = {"rows": []}, threading.Lock()

def run_gpu(gpu):
    port = 8000 + gpu
    for name, extra in PLAN[gpu].items():
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", MODEL, "--port", str(port), *BASE, *extra]
        p = subprocess.Popen(cmd, env=env, stdout=open(f"{OUT}/vllm_{name}.log", "w"), stderr=subprocess.STDOUT)
        t0, ok = time.time(), False
        while time.time() - t0 < 1500:
            if p.poll() is not None: break
            if up(port): ok = True; break
            time.sleep(10)
        row = {"config": name, "gpu": gpu, "ready": ok, "startup_s": round(time.time() - t0)}
        if ok:
            try:
                one(port, "warm up: write a 2-bit counter in Verilog.")
                t = time.time()
                with ThreadPoolExecutor(CONC) as ex:
                    res = list(ex.map(lambda q: one(port, q), PROMPTS))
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
        try: p.wait(60)
        except Exception: p.kill()
        time.sleep(15)

ths = [threading.Thread(target=run_gpu, args=(g,)) for g in PLAN]
for th in ths: th.start()
for th in ths: th.join()
json.dump(results, open(f"{OUT}/prefill.json", "w"), indent=2)
log("done")
