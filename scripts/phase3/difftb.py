#!/usr/bin/env python3
"""Differential testbench for dev tasks that have a reference design but no
testbench (VerilogDB).

The candidate and the reference (renamed <name>_ref) get the same random
stimulus. Outputs are compared every cycle (sequential) or after every input
change (combinational). A check only counts where the reference output is
fully known (no X/Z). Pass = at least one counted check and zero mismatches.

A design qualifies as a dev task only if the reference passes against
itself, its outputs actually change during the run, and most checks count.

CLI:
  difftb.py grade  --ref ref.v --cand cand.v --top NAME [--seed N]
  difftb.py selftest --ref ref.v --top NAME
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

CLOCK = re.compile(r"^(clk|clock|i_clk|clk_i|clk_in|sys_clk|aclk|pclk|hclk|wb_clk_i|clka)$", re.I)
RESET = re.compile(r"^(rst|reset|rst_n|rstn|nrst|reset_n|resetn|rst_b|reset_b|areset|aresetn|arst|arst_n|i_rst|rst_i|i_rst_n|rst_ni|sys_rst|sys_rst_n|n_rst|wb_rst_i)$", re.I)
ACTIVE_LOW = re.compile(r"(_n|n_|_b|_ni|^n|rstn|resetn|aresetn)", re.I)
BAD_SYS = re.compile(r"\$(random|urandom|time|realtime|fopen|readmem|display|finish|stop|write)\b")
SEQ_COMB_CYCLES = (2000, 1000)


def _run(cmd, cwd, timeout=30):
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None


def ports_of(code: str, top: str | None = None) -> tuple[str, dict] | None:
    """(top, {port: (direction, width)}) via yosys, or None."""
    with tempfile.TemporaryDirectory() as td:
        Path(td, "m.v").write_text(code)
        top_arg = f"-top {top}" if top else "-auto-top"
        r = _run(["yosys", "-q", "-p", f"read_verilog -sv m.v; hierarchy {top_arg}; proc; write_json m.json"], td)
        if r is None or r.returncode != 0 or not Path(td, "m.json").exists():
            return None
        mods = json.loads(Path(td, "m.json").read_text())["modules"]
    if not mods:
        return None
    name = top if top in mods else next(iter(mods))
    ports = {p: (v["direction"], len(v["bits"])) for p, v in mods[name]["ports"].items()}
    return name, ports


def reset_active_low(code: str, rst: str) -> bool | None:
    """Polarity from how the reference uses the reset, None if unclear."""
    r = re.escape(rst)
    if re.search(rf"negedge\s+{r}\b", code) or re.search(rf"if\s*\(\s*[!~]\s*{r}\s*\)", code) \
            or re.search(rf"\b{r}\s*==\s*(1'b0|0)\b", code):
        return True
    if re.search(rf"posedge\s+{r}\b", code) or re.search(rf"if\s*\(\s*{r}\s*\)", code) \
            or re.search(rf"\b{r}\s*==\s*(1'b1|1)\b", code):
        return False
    return None


def constants(code: str, limit: int = 16) -> list[int]:
    """Numeric constants in the reference, used to bias the stimulus so that
    compare-with-constant branches (counter == 59, opcode == 3'b101) get hit."""
    vals = []
    body = re.sub(r"//.*|/\*.*?\*/", "", code, flags=re.S)
    for m in re.finditer(r"(\d*)'[sS]?([bBoOdDhH])([0-9a-fA-F_]+)", body):
        base = {"b": 2, "o": 8, "d": 10, "h": 16}[m.group(2).lower()]
        try:
            vals.append(int(m.group(3).replace("_", ""), base))
        except ValueError:
            pass
    for m in re.finditer(r"(?<!['\w])(\d+)(?![\w'])", body):
        vals.append(int(m.group(1)))
    out = []
    for v in vals:
        for x in (v, v - 1, v + 1):
            if x >= 0 and x not in out:
                out.append(x)
    return out[:limit]


def classify(ports: dict, code: str = "") -> tuple[str | None, str | None, bool]:
    clocks = [p for p, (d, w) in ports.items() if d == "input" and w == 1 and CLOCK.match(p)]
    resets = [p for p, (d, w) in ports.items() if d == "input" and w == 1 and RESET.match(p)]
    clk = clocks[0] if len(clocks) == 1 else None
    rst = resets[0] if len(resets) == 1 else None
    low = bool(rst and ACTIVE_LOW.search(rst))
    if rst and code:
        found = reset_active_low(code, rst)
        if found is not None:
            low = found
    return clk, rst, low


def is_sequential(r: dict) -> bool:
    return bool(r.get("_clk"))


def rename_module(code: str, top: str, new: str) -> str:
    return re.sub(rf"\bmodule\s+{re.escape(top)}\b", f"module {new}", code, count=1)


def make_tb(top: str, ports: dict, clk: str | None, rst: str | None, low: bool, seed: int, cycles: int,
            consts: list[int] | None = None, ref_name: str | None = None, wave: bool = False,
            tb_name: str = "tb") -> str:
    """Testbench in the harness's RTLLM_V2_WAVE style: module `tb`, outputs as
    <port>_ref / <port>_dut, a tb_match wire, wave.vcd, and the
    "Mismatches: N in M samples" and "Your Design Passed" lines the existing
    evaluators parse. TB-internal names start with tb_ to avoid port clashes."""
    consts = consts or []
    ref_name = ref_name or f"{top}_ref"
    ins = [(p, w) for p, (d, w) in ports.items() if d == "input" and p not in (clk, rst)]
    outs = [(p, w) for p, (d, w) in ports.items() if d == "output"]
    L = ["`timescale 1ns/1ns", f"module {tb_name};"]
    if clk:
        L.append(f"  reg {clk} = 0;")
    if rst:
        L.append(f"  reg {rst};")
    for p, w in ins:
        L.append(f"  reg [{w-1}:0] {p};")
    for p, w in outs:
        L.append(f"  wire [{w-1}:0] {p}_ref, {p}_dut;")
        L.append(f"  reg  [{w-1}:0] tb_last_{p}; reg tb_seen_{p}; reg tb_chg_{p};")
        L.append(f"  integer tb_err_{p} = 0, tb_errt_{p} = 0;")
    allp = ([clk] if clk else []) + ([rst] if rst else []) + [p for p, _ in ins]
    conn_ref = ", ".join([f".{p}({p})" for p in allp] + [f".{p}({p}_ref)" for p, _ in outs])
    conn_dut = ", ".join([f".{p}({p})" for p in allp] + [f".{p}({p}_dut)" for p, _ in outs])
    L.append(f"  {ref_name} ref_model ({conn_ref});")
    L.append(f"  {top} dut ({conn_dut});")
    match = " && ".join([f"({p}_ref === {p}_dut)" for p, _ in outs]) or "1'b1"
    L.append(f"  wire tb_match = {match};")
    L.append(f"  integer tb_seed = {seed}; integer tb_i, tb_checks = 0, tb_errors = 0, tb_xs = 0, tb_samples = 0, tb_bad = 0;")
    if clk:
        L.append(f"  always #5 {clk} = ~{clk};")
    if wave:
        L.append(f'  initial begin $dumpfile("wave.vcd"); $dumpvars(0, {tb_name}); end')

    def rnd(w):
        n = (w + 31) // 32
        return "{" + ", ".join(["$random(tb_seed)"] * n) + "}"

    # each input: 1/4 a constant from the reference (masked to width),
    # 1/16 all zeros, 1/16 all ones, otherwise uniform random
    L.append("  integer tb_pick;")
    L.append("  task tb_drive; begin")
    for p, w in ins:
        L.append("    tb_pick = $random(tb_seed) & 31;")
        L.append(f"    if (tb_pick < {8 if consts else 0}) case ($unsigned($random(tb_seed)) % {max(len(consts), 1)})")
        for j, c in enumerate(consts or [0]):
            L.append(f"      {j}: {p} = {c & ((1 << w) - 1)};")
        L.append(f"      default: {p} = 0; endcase")
        L.append(f"    else if (tb_pick < 10) {p} = 0; else if (tb_pick < 12) {p} = ~0; else {p} = {rnd(w)};")
    L.append("  end endtask")
    L.append("  task tb_check; begin")
    L.append("    tb_samples = tb_samples + 1; tb_bad = 0;")
    for p, w in outs:
        L.append(
            f"    if (^{p}_ref === 1'bx) tb_xs = tb_xs + 1; else begin tb_checks = tb_checks + 1;"
            f" if ({p}_dut !== {p}_ref) begin tb_errors = tb_errors + 1; tb_bad = 1;"
            f" if (tb_err_{p} == 0) tb_errt_{p} = $time; tb_err_{p} = tb_err_{p} + 1;"
            f" if (tb_errors <= 5) $display(\"MISMATCH t=%0t {p} ref=%h dut=%h\", $time, {p}_ref, {p}_dut); end"
            f" if (tb_seen_{p} && {p}_ref !== tb_last_{p}) tb_chg_{p} = 1; tb_last_{p} = {p}_ref; tb_seen_{p} = 1; end"
        )
    L.append("  end endtask")
    L.append("  integer tb_bad_samples = 0;")
    L.append("  initial begin")
    for p, _ in outs:
        L.append(f"    tb_seen_{p} = 0; tb_chg_{p} = 0;")
    on, off = ("1'b0", "1'b1") if low else ("1'b1", "1'b0")
    if rst:
        L.append(f"    {rst} = {on};")
    L.append("    tb_drive;")
    step = "tb_check; tb_bad_samples = tb_bad_samples + tb_bad; tb_drive;"
    if clk:
        L.append(f"    repeat (3) @(negedge {clk});")
        if rst:
            L.append(f"    {rst} = {off};")
        L.append(f"    for (tb_i = 0; tb_i < {cycles}; tb_i = tb_i + 1) begin")
        L.append(f"      @(negedge {clk}); {step}")
        if rst:
            L.append(f"      if (($random(tb_seed) & 511) == 0) {rst} = {on}; else {rst} = {off};")
        L.append("    end")
    else:
        if rst:
            L.append(f"    #5 {rst} = {off};")
        L.append(f"    for (tb_i = 0; tb_i < {cycles}; tb_i = tb_i + 1) begin")
        L.append(f"      #5; {step}")
        L.append("    end")
    chg = " + ".join([f"tb_chg_{p}" for p, _ in outs]) or "0"
    L.append(f"    $display(\"RESULT checks=%0d errors=%0d xs=%0d changed=%0d outputs={len(outs)}\", tb_checks, tb_errors, tb_xs, {chg});")
    # the same Hint lines as RTLLM_V2_WAVE testbenches; wave_tool.parse_mismatch reads them
    for p, _ in outs:
        L.append(f'    if (tb_err_{p}) $display("Hint: Output \'%s\' has %0d mismatches. First mismatch occurred at time %0d.", "{p}", tb_err_{p}, tb_errt_{p});')
        L.append(f'    else $display("Hint: Output \'%s\' has no mismatches.", "{p}");')
    L.append('    $display("Hint: Total mismatched samples is %0d out of %0d samples", tb_bad_samples, tb_samples);')
    L.append('    $display("Mismatches: %0d in %0d samples", tb_bad_samples, tb_samples);')
    L.append('    if (tb_errors == 0 && tb_checks > 0) $display("===========Your Design Passed===========");')
    L.append('    else $display("===========Error===========");')
    L.append("    $finish;")
    L.append("  end")
    L.append("endmodule")
    return "\n".join(L) + "\n"


def simulate(ref_code: str, cand_code: str, top: str, seed: int = 1, cycles: int | None = None,
             meta: tuple | None = None) -> dict:
    info = meta or ports_of(ref_code, top)
    if info is None:
        return {"ok": False, "why": "ref_ports"}
    top, ports = info
    clk, rst, low = classify(ports, ref_code)
    cycles = cycles or SEQ_COMB_CYCLES[0 if clk else 1]
    tb = make_tb(top, ports, clk, rst, low, seed, cycles, constants(ref_code))
    with tempfile.TemporaryDirectory() as td:
        Path(td, "ref.v").write_text(rename_module(ref_code, top, f"{top}_ref"))
        Path(td, "cand.v").write_text(cand_code)
        Path(td, "tb.v").write_text(tb)
        c = _run(["iverilog", "-g2012", "-o", "sim", "tb.v", "ref.v", "cand.v"], td)
        if c is None or c.returncode != 0:
            return {"ok": False, "why": "compile", "log": (c.stderr if c else "timeout")[-2000:]}
        s = _run(["vvp", "-n", "sim"], td, timeout=60)
        if s is None:
            return {"ok": False, "why": "sim_timeout"}
    m = re.search(r"RESULT checks=(\d+) errors=(\d+) xs=(\d+) changed=(\d+) outputs=(\d+)", s.stdout)
    if not m:
        return {"ok": False, "why": "no_result", "log": s.stdout[-2000:]}
    checks, errors, xs, changed, nout = map(int, m.groups())
    return {"ok": checks > 0 and errors == 0, "checks": checks, "errors": errors, "xs": xs,
            "changed": changed, "outputs": nout, "clk": clk, "rst": rst, "active_low": low,
            "mismatches": re.findall(r"MISMATCH.*", s.stdout)[:5]}


def dev_candidate(r: dict) -> tuple[bool, str]:
    """Cheap filters, then a ref-vs-ref self test. Sets r['_clk'] on success."""
    code = r.get("verilog_code") or ""
    desc = r.get("description") or ""
    if len(desc.split()) < 12:
        return False, "short_description"
    if not 60 <= r.get("tokens", 0) <= 1500:
        return False, "size"
    if BAD_SYS.search(code):
        return False, "system_task"
    info = ports_of(code)
    if info is None:
        return False, "yosys"
    top, ports = info
    if any(d == "inout" for d, _ in ports.values()):
        return False, "inout"
    outs = [p for p, (d, _) in ports.items() if d == "output"]
    if not outs:
        return False, "no_output"
    if sum(w for d, w in ports.values() if d == "input") > 512:
        return False, "too_wide"
    clk, rst, low = classify(ports, code)
    edges = set(re.findall(r"(?:posedge|negedge)\s+([A-Za-z_][A-Za-z0-9_]*)", code))
    if edges - {clk, rst}:
        return False, "other_clock"
    if edges and not clk:
        return False, "no_clock_port"
    st = simulate(code, code, top, seed=1, meta=info)
    if not st.get("ok"):
        return False, "selftest_" + st.get("why", "fail")
    if st["changed"] == 0:
        return False, "constant_outputs"
    if st["xs"] > st["checks"]:
        return False, "mostly_x"
    r["_clk"] = clk
    r["_top"] = top
    return True, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["grade", "selftest"])
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--cand", type=Path)
    ap.add_argument("--top")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    ref = a.ref.read_text()
    cand = ref if a.mode == "selftest" else a.cand.read_text()
    info = ports_of(ref, a.top)
    print(json.dumps(simulate(ref, cand, info[0] if info else a.top, a.seed, meta=info), indent=1))


if __name__ == "__main__":
    main()
