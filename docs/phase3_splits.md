# Phase 3: build split and dev set from VerilogDB

VerilogDB (38,417 JSON records, from deep-chip.org) is kept outside the repo
at `~/data/verilogdb/raw` because of its upstream licences. This repo holds
only the scripts, the record ids and the reports.

## Rebuild

```bash
.venv/bin/python scripts/phase3/build_splits.py --jobs 9      # ~11 min on the M4
.venv/bin/python scripts/phase3/make_dev_benchmark.py         # data/VDB_DEV, data/VDB_DEV_WAVE
.venv/bin/python scripts/phase3/mutation_check.py --json splits/verilogdb_v1/mutation_check.json
```

Outputs:

- `~/data/verilogdb/splits/v1/{build,dev}.jsonl`: the records themselves (not in git)
- `splits/verilogdb_v1/`: `build_ids.txt`, `build_testable_ids.txt`, `dev_ids.txt`,
  `manifest.json` (counts, thresholds, seed), `leak_report.json` (leak counts by
  reason only) and `mutation_check.json`. The full leak report, which names the
  benchmark item each dropped group matched, is in
  `~/data/verilogdb/splits/v1/leak_report.json` and stays out of git
- `data/VDB_DEV*`: the dev benchmark in the RTLLM v2 layout (git-ignored)

The seed is fixed (20261223), so a rebuild from the same input gives the same
split. `manifest.json` records a hash of the input record ids.

## Filters, in order

1. **Basic:** exactly one `module`, no `` `include ``, no standard-cell library
   wrappers (sky130, gf180 and similar), code present.
2. **Leak check against RTLLM v2 (50) and VerilogEval v2 (156).** Any hit drops
   the record's whole module-name group:
   - name equals a benchmark task name, or a module name defined in a benchmark reference
   - near-miss name (difflib ratio ≥ 0.88, e.g. `comparitor_4bit`)
   - exact normalised code equals a benchmark reference
   - token 5-gram Jaccard ≥ 0.5 with any benchmark reference
   - description word Jaccard ≥ 0.5 with any benchmark prompt, or ≥ 85% of the
     description's words found in one prompt (descriptions are one sentence,
     prompts are long, so Jaccard alone misses same-task descriptions)
3. **Compiles on its own** with Icarus (`-g2012`).
4. **Exact duplicates** inside VerilogDB (normalised code) are kept once.

Groups (all records with the same normalised module name) never straddle the
build split and the dev set. Build records that are near-copies of a dev task
(5-gram Jaccard ≥ 0.5) are also removed from the build split.

## Dev set (80 tasks: 48 sequential, 32 combinational)

A dev task needs a description of at least 12 words, 60 to 1,500 tokens, at
most one clock and one reset, no inout, no system tasks, and a testbench that
works (see below). Tasks are picked at random with the fixed seed, one per
group, skipping near-copies of tasks already picked.

The task prompt is the VerilogDB description plus the exact module interface
(name, parameter defaults, port names and widths), because the candidate is
wired to the testbench by port name. Task id = module name, as in RTLLM.

**Open point:** VerilogDB descriptions are one sentence, so some dev tasks are
underspecified compared with RTLLM's long specs. One option is to have the big
model write a fuller spec from each reference design. That costs DeepSeek
money, so it waits for Bhar's call.

## Differential testbench (`scripts/phase3/difftb.py`)

VerilogDB has no testbenches. The candidate and the reference (renamed
`verified_<top>`) get the same stimulus: 2,000 clock cycles for sequential
designs or 1,000 input changes for combinational ones. Each input takes a
constant from the reference code (±1) a quarter of the time, all zeros or all
ones 1/8 of the time, and a uniform random value otherwise. The constants are
there so that compare-with-constant branches (`count == 59`) actually get hit.
Reset polarity is read from the reference code. Reset is held for 3 cycles,
then pulsed at random (1 in 512 cycles).

A check counts only where the reference output is fully known (no X or Z).
Pass means at least one counted check and zero mismatches.

A design becomes a dev task only if:

- the reference passes against itself
- its outputs change during the run
- fewer checks are X than known
- the testbench catches at least 60% of one-operator mutants of the reference

The mutants swap one operator each: `+`→`-`, `&`→`|`, `==`→`!=`, `1'b0`→`1'b1`,
`<`→`>`, `^`→`&`, `||`→`&&`, or drop a `~`.

Result on the 80 dev tasks: 175 of 183 compiling mutants caught (95.6%). Some
of the survivors are equivalent mutants.

The testbench prints the same lines as the RTLLM_V2_WAVE testbenches
(`Hint: Output '<p>' has N mismatches. First mismatch occurred at time T.`,
`Mismatches: N in M samples`), dumps `wave.vcd`, and names signals
`<port>_ref` / `<port>_dut`, so wave debug works unchanged. The scoring copy
prints `Your Design Passed`.

## Harness

`--benchmark VDB_DEV` loads `data/VDB_DEV`, debugs against `data/VDB_DEV_WAVE`
(reference included, waveforms) and scores against `data/VDB_DEV`. The wave
tool treats it like RTLLM2 (`RTLLM2_STYLE` in `wave_tool.py`). Kaggle jobs
with `"benchmark": "VDB_DEV"` ship both folders in the private dataset.

Checks done:

- all 80 reference designs pass through the full harness with the stub model
- a planted bug (`+ 1` → `+ 2` in `mod16_counter`) fails, enters wave debug,
  produces the waveform table, and is fixed by the stub's next answer

## Counts (v1)

See `splits/verilogdb_v1/manifest.json`.

- From 38,417 records: 15,228 do not compile alone (most need submodules),
  6,901 are cell-library wrappers, and 6,928 are exact duplicates.
- 2,151 are dropped by the leak check. 23 of these are exact copies of
  benchmark references, which is why the check matters.
- About 6,600 build records remain, about 4,400 of them with a description.
  `build_testable_ids.txt` lists the 708 the differential testbench can grade.
  The big model can run the full VeriMA loop on these to write memory.
