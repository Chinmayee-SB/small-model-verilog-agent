# Memory schema (M3) and expert rules (M4)

Written by the ECE lead ("Classes for Verilog Agent Memory", kept outside git
in `ece_docs/`). Sources: Nyasulu, *Introduction to Verilog* (2001); Madhavan,
*Quick Reference for Verilog HDL* (1995); Cadence, *Verilog Language Reference*.
Built from general Verilog practice only; no benchmark problems were used.

## Fields of a structured lesson (M3) and of a rule (M4)

| field | values |
|---|---|
| design_class | combinational, FSM, counter, shift register, FIFO, valid/ready handshake, arithmetic, memory |
| bug_class | reset, blocking vs non-blocking, off-by-one cycle, inferred latch or missing default, bit width or sign extension, combinational loop, wrong state transition, wrong boundary value, handshake protocol violation, other |
| failure_signature | wrong only after reset, stuck value, output shifted by N cycles, wrong at boundary values, wrong value on ordinary inputs |
| trigger | when the lesson applies, one sentence |
| text | the lesson (what the model sees): rule, why, short corrected example |

## Banks

- **M4** `memory_banks/m4_expert_rules.jsonl`: the 30 rules, built with
  `scripts/phase4/build_m4_rules.py` from `pdftotext -layout` output.
- **M3**: the M2 lessons (DeepSeek, build split) rewritten into the fields above
  with `scripts/phase5/build_m3_bank.py` (output in `result/m3build/`, not in git).
- **M5**: M3 + M4.

Rules must be frozen with a dated git tag before any test-set run.
