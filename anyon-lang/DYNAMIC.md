# Dynamic circuits: mid-circuit measurement and classical control flow

This closes the two gaps flagged as the biggest ones in the earlier
OpenQASM/Q# comparison: measuring a qubit *during* a circuit (not just at
the end), and running different gates depending on that measurement's
result.

## Why this needed a separate execution model

Everything in `compiler.py`/`expand.py` compiles to a *static* circuit — a
fixed list of gates, always the same regardless of what happens during
simulation. That's fundamentally incompatible with "measure a qubit, then
run gate A or gate B depending on the result" — the actual sequence of
gates depends on a random outcome, so there is no single fixed column list
to compile to.

Real quantum programs (and IBM's actual "dynamic circuits" feature,
OpenQASM 3's classical control flow, Q#'s `if` statements) handle this by
treating each execution as a **stochastic trajectory**: run the program
once, get one random measurement-and-branch path through it; run it again,
possibly get a different path. "Running a circuit with 1000 shots" means
1000 independent trajectories, not 1000 replays of the same fixed
computation. `dynamic_engine.py` implements exactly this.

## What's built

- **`dynamic_engine.py`** — a trajectory-based interpreter. Measurement
  (`_measure_and_collapse`) is implemented as the actual Born-rule
  projective measurement: sample an outcome weighted by the qubit's true
  marginal probability, zero out amplitudes inconsistent with that outcome,
  renormalize. This reuses the exact same gate-application primitives
  (`apply_single_qubit_gate`, `apply_cnot`, `apply_cz`) already verified in
  `gpu-worker/engine.py` — no new gate math, only new control logic.
- **`dynamic_lang.py`** — parses an extended `.anyon` syntax (`measure q[i]
  -> c[j]`, `if c[j] == v { ... }`) into the instruction-list format
  `dynamic_engine.py` consumes. Deliberately a **separate** parser from
  `parser.py`, not a bolt-on extension — keeps branching logic entirely out
  of the already-verified static compiler, at the cost of some code
  duplication (gate-argument parsing is similar in both).

## What's proven, not just claimed

The centerpiece test is **quantum teleportation** (Bennett et al., 1993) —
chosen deliberately because it's *impossible* to implement without both
mid-circuit measurement and classical-conditioned gates working correctly.
There's no way to fake this with a static gate list.

- Ran the protocol across 5 different message states (`examples/teleportation.anyon`
  and the equivalent hand-built Python instruction list), each checked
  against the exact theoretical measurement probability
  (`sin²(θ/2)`) — all matched to within statistical tolerance over 4000
  shots per angle.
- **Negative control**: removed the classical corrections and reran — the
  result correctly degrades to ~50/50, uncorrelated with the message state.
  This is the check that would catch the corrections being a no-op (e.g. an
  `if` condition that never fires due to a bug) — if the "without
  corrections" case had also matched the message state, that would mean
  the branching logic wasn't doing anything.
- **Projective collapse check**: measuring a qubit twice in a row (with no
  gate in between) must always give the same result both times — verified
  across 2000 shots with zero disagreements.
- **Text-vs-instructions agreement**: the same discipline as the static
  language — `.anyon` source compiled through `dynamic_lang.py` produces
  byte-identical instructions to, and identical results (same seed) as, a
  hand-built Python instruction list for the same circuit.

## What's still missing

- **No `repeat`/`def` support inside dynamic programs.** The macro
  expansion in `expand.py` was deliberately kept separate from
  `dynamic_lang.py` to avoid entangling two different execution models in
  one compiler pass. Adding it is mechanical (the same expansion algorithm
  applies) but hasn't been done.
- **No `while` loops** (only `if`) — a measurement-conditioned loop (like
  repeat-until-success circuits, a real technique in error correction)
  isn't expressible yet.
- **No boolean combinations** (`if c[0] == 1 and c[1] == 0`) — only a
  single classical-bit equality check per `if`.
- **Shot-count scaling**: each shot re-runs the entire trajectory from
  scratch in Python, with no batching — fine for the small circuits tested
  here, but would need the same kind of optimization work as the QML
  training loop's parameter-shift evaluations for larger circuits or higher
  shot counts.

## Try it

```bash
cd anyon-lang
python3 cli_dynamic.py examples/teleportation.anyon --shots 4000
python3 test_dynamic.py        # engine-level tests (Python instruction lists)
python3 test_dynamic_lang.py   # language-level tests (.anyon source)
```
