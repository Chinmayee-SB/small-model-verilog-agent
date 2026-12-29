"""Rewrite the raw M2 lessons (DeepSeek, build split) into the M3 schema.

Fields follow docs/memory_schema.md. One DeepSeek call per lesson, thinking
off, small output cap. Guards: off-peak only, a minimum balance, a total cost
cap, resume from the output file.

  python scripts/phase5/build_m3_bank.py --limit 1      # test on one lesson
  python scripts/phase5/build_m3_bank.py                # the rest
"""
import argparse, csv, datetime as dt, json, os, sys, time, urllib.request
from pathlib import Path
from openai import OpenAI

DESIGN = ["combinational", "FSM", "counter", "shift register", "FIFO",
          "valid/ready handshake", "arithmetic", "memory"]
BUG = ["reset", "blocking vs non-blocking", "off-by-one cycle",
       "inferred latch or missing default", "bit width or sign extension",
       "combinational loop", "wrong state transition", "wrong boundary value",
       "handshake protocol violation", "other"]
SIG = ["wrong only after reset", "stuck value", "output shifted by N cycles",
       "wrong at boundary values", "wrong value on ordinary inputs"]
PRICE = {"hit": 0.003e-6, "miss": 0.15e-6, "out": 0.6e-6}  # off-peak, USD/token

PROMPT = """You turn a lesson written by a Verilog agent into a structured memory entry
that will help a SMALL model on OTHER, unseen design problems.

Problem the lesson came from (context only):
<<<{desc}>>>

Raw lesson:
<<<{lesson}>>>

Return one JSON object with exactly these keys:
- "design_class": one of {design}
- "bug_class": one of {bug}
- "failure_signature": one of {sig}
- "trigger": one sentence: when a designer should apply this lesson
- "text": at most 110 words: "Rule: ..." (one general, actionable rule), then
  "Why: ..." (one sentence), then optionally "Example:" with at most 6 lines of
  Verilog. Do not name this specific problem, its module or its signals; make
  the rule general.
Pick the closest value from each list even if the fit is loose."""


def off_peak(now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    if now.weekday() >= 5:
        return True
    h = now.hour + now.minute / 60
    # peak 01:00-04:00 and 06:00-10:00 UTC; keep 10 min margin before each
    return not (0.83 <= h < 4 or 5.83 <= h < 10)


def balance(key):
    req = urllib.request.Request("https://api.deepseek.com/user/balance",
                                 headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        info = json.load(r)["balance_infos"]
    return sum(float(b["total_balance"]) for b in info if b["currency"] == "USD")


def valid(o):
    return (isinstance(o, dict) and o.get("design_class") in DESIGN
            and o.get("bug_class") in BUG and o.get("failure_signature") in SIG
            and isinstance(o.get("trigger"), str) and o["trigger"].strip()
            and isinstance(o.get("text"), str) and o["text"].strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="result/m2build/m2_bank_raw.jsonl")
    ap.add_argument("--out", default="result/m3build/m3_bank.jsonl")
    ap.add_argument("--desc-root", default="data/VDB_BUILD")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-balance", type=float, default=3.05)
    ap.add_argument("--cost-cap", type=float, default=0.25)
    ap.add_argument("--max-tokens", type=int, default=900)
    a = ap.parse_args()

    key = os.environ["DEEPSEEK_API_KEY"]
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    todo = [json.loads(l) for l in open(a.src)]
    todo = [x for x in todo if x["id"] not in done]
    if a.limit:
        todo = todo[:a.limit]
    bal = balance(key)
    print(f"balance ${bal:.2f}, {len(done)} done, {len(todo)} to do")
    if bal < a.min_balance:
        sys.exit("balance below minimum, not starting")

    client = OpenAI(base_url="https://api.deepseek.com", api_key=key, timeout=300)
    log = out.with_name("m3_tokens.csv"); new_log = not log.exists()
    spent = 0.0
    with out.open("a") as fo, log.open("a", newline="") as fl:
        w = csv.writer(fl)
        if new_log:
            w.writerow(["id", "hit", "miss", "out", "reasoning", "usd", "finish", "valid"])
        for x in todo:
            if not off_peak():
                sys.exit("peak hours: stopping (rerun later to resume)")
            if spent >= a.cost_cap:
                sys.exit(f"cost cap ${a.cost_cap} reached")
            d = Path(a.desc_root) / x["id"] / "design_description.txt"
            desc = d.read_text()[:1500] if d.exists() else "(not available)"
            msg = PROMPT.format(desc=desc, lesson=x["text"], design=DESIGN, bug=BUG, sig=SIG)
            obj, tries = None, 0
            while tries < 2 and not valid(obj):
                tries += 1
                r = client.chat.completions.create(
                    model="deepseek-flash", temperature=0.2, max_tokens=a.max_tokens,
                    messages=[{"role": "user", "content": msg}],
                    response_format={"type": "json_object"},
                    extra_body={"thinking": {"type": "disabled"}})
                u = r.usage
                hit = getattr(u, "prompt_cache_hit_tokens", 0) or 0
                miss = getattr(u, "prompt_cache_miss_tokens", u.prompt_tokens - hit) or 0
                det = getattr(u, "completion_tokens_details", None)
                rea = getattr(det, "reasoning_tokens", 0) or 0
                usd = hit * PRICE["hit"] + miss * PRICE["miss"] + u.completion_tokens * PRICE["out"]
                spent += usd
                try:
                    obj = json.loads(r.choices[0].message.content)
                except Exception:
                    obj = None
                w.writerow([x["id"], hit, miss, u.completion_tokens, rea, f"{usd:.6f}",
                            r.choices[0].finish_reason, bool(valid(obj))]); fl.flush()
            if not valid(obj):
                print(f"{x['id']}: invalid after {tries} tries, skipped"); continue
            rec = {"id": x["id"], **{k: obj[k].strip() for k in
                   ("design_class", "bug_class", "failure_signature", "trigger", "text")},
                   "source": "deepseek-flash (M2 rewrite)"}
            fo.write(json.dumps(rec) + "\n"); fo.flush()
            print(f"{x['id']}: {rec['design_class']} / {rec['bug_class']}  ${spent:.4f}")
    print(f"spent about ${spent:.4f}")


if __name__ == "__main__":
    main()
