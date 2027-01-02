# Memory schema (M3) and expert rules (M4)

Written by the ECE lead ("Classes for Verilog Agent Memory", kept outside git
in `ece_docs/`). Sources: Nyasulu, *Introduction to Verilog* (2001); Madhavan,
*Quick Reference for Verilog HDL* (1995); Cadence, *Verilog Language Reference*.
Built from general Verilog practice only; no benchmark problems were used.

## Fields of a structured lesson (M3) and of a rule (M4)

| field | values |
|---|---|
| design_class | combinational, FSM, counter, shift register, FIFO, valid/ready handshake, arithmetic, memory, register (v1) |
| bug_class | reset, blocking vs non-blocking, off-by-one cycle, inferred latch or missing default, bit width or sign extension, combinational loop, wrong state transition, wrong boundary value, handshake protocol violation, other, none (v1: general advice, no bug) |
| failure_signature | wrong only after reset, stuck value, output shifted by N cycles, wrong at boundary values, wrong value on ordinary inputs, none (v1: general advice, no bug) |
| trigger | when the lesson applies, one sentence |
| text | the lesson (what the model sees): rule, why, short corrected example |

## Banks

- **M4** `memory_banks/m4_expert_rules.jsonl`: the 30 rules, built with
  `scripts/phase4/build_m4_rules.py` from `pdftotext -layout` output.
- **M3**: the M2 lessons (DeepSeek, build split) rewritten into the fields above
  with `scripts/phase5/build_m3_bank.py` (output in `result/m3build/`, not in git).
- **M5**: M3 + M4.

## Versions

- **v0** (commit dd1bce2): 30 rules and the first M3 tags. Used by the Gate 2
  dev run (gate2a). Kept unchanged.
- **v1** (2027-01-02): the ECE lead's corrections (kept outside git in
  `ece_docs/corrected_docs/`).
  - `memory_banks/m4_expert_rules_v1.jsonl`, 36 rules: fixes to rules 3, 4, 6, 18 and 30.
  - Rules 31-36 were drafted by Claude (general Verilog practice, no
    benchmark problems) and checked and kept by the ECE lead. The paper
    should describe them that way, not as purely expert-written.
  - M3 tags: 62 changes across 36 of the 57 lessons, adding the values
    `register` and `none` above, applied to `result/m3build/m3_bank_v1.jsonl`.
  - Banks: `scripts/phase5/build_banks.py --version v1` writes `data/banks/{m3,m4,m5}_v1.jsonl`.

Rules must be frozen with a dated git tag before any test-set run.
