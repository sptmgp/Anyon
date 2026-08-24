# Anyon Circuit Language (ACL) — what's real, what's missing

## What's built and verified

A real lexer → parser → compiler pipeline, not a string-templating hack:

- **`lexer.py`** — regex-based tokenizer with proper line/column tracking.
- **`parser.py`** — recursive-descent parser producing an AST (`Program`,
  `GateStmt`), matching the documented grammar exactly.
- **`compiler.py`** — translates the AST into the *same* column-based
  circuit JSON that `backend/src/lib/quantumEngine.js` and
  `gpu-worker/engine.py` already consume and have been verified against
  known quantum-state identities. The compiler doesn't reimplement any
  simulation math — correctness of *execution* was already established
  elsewhere; this only needs to be a faithful, validated translation from
  syntax to that existing data structure.
- **`sdk.py`** — a Qiskit-style Python API (`Circuit(2).h(0).cnot(0, 1)`)
  that builds the identical circuit structure via method calls instead of
  parsed text.

**The test that matters most** (`test_lang.py::test_language_and_sdk_produce_identical_circuits`):
the same circuit built via `.anyon` source and via SDK method calls
produces byte-identical compiled JSON and identical simulation results.
This is the check that would catch the language and the SDK silently
drifting apart over time — a real risk any time two authoring paths are
meant to be equivalent.

Also tested: correct probabilities on the Bell/GHZ examples, a full
round-trip (SDK circuit → exported `.anyon` text → reparsed → must match
the original), and — importantly for anyone actually trying to debug a
circuit — that errors report the correct line number and a clear message
(unknown gate, out-of-range qubit index, malformed bracket syntax, a CNOT
with identical control/target).

## Design decisions worth explaining

- **One statement = one column (moment).** Gates on different lines never
  run in parallel even if they touch disjoint qubits, mirroring Cirq's
  `Moment` model. This trades circuit compactness for unambiguous
  semantics — there's no scheduling pass trying to guess what you meant to
  parallelize. A future optimization pass could pack independent gates into
  shared columns, but that's a performance optimization, not a correctness
  requirement, so it's deliberately not built yet.
- **Gate set matches the underlying engine exactly**: `H, X, Y, Z, S, SDG,
  T, TDG` (fixed), `RX, RY, RZ` (parameterized), `CNOT, CZ` (two-qubit).
  Nothing in the language exists that the simulator can't execute, and vice
  versa — no orphaned syntax, no silently-unsupported gates.

## What's missing versus real quantum languages (OpenQASM 3, Q#)

Being direct about the gap, the same way the rest of this project has been:

| Feature | OpenQASM 3 / Q# | Anyon Circuit Language |
|---|---|---|
| Classical control flow (if/while on measurement results) | Yes | No — this is a straight-line gate list, no branching |
| Subroutines / custom gate definitions | Yes | No — no way to define a reusable named gate or circuit block |
| Loops (repeat a gate pattern N times) | Yes | No — must write out every gate explicitly |
| Measurement mid-circuit (not just at the end) | Yes | No — measurement is only the final shot-sampling step, not a circuit operation |
| Classical registers / bit manipulation | Yes | No |
| Multiple qubit registers / named registers | Yes (`qubit[4] q;` style) | No — a single flat `q[i]` index space |
| Optimization/scheduling passes | Yes (transpilers) | No — one statement, one column, always |
| Standard library of common circuit patterns | Yes (Qiskit's circuit library) | No — only the example files in `examples/` |

None of these are small. Classical control flow in particular is a real
language-design undertaking (it changes the compiler from "translate AST
to a fixed circuit" into "the circuit depends on runtime measurement
outcomes," which doesn't fit the current dense-state-vector execution model
without rethinking how mid-circuit measurement and classical feedback would
even work in a simulator). Loops and subroutines are more approachable
next steps if this gets built out further — they're a compiler-only
change (expand the AST before compilation), not a change to the execution
engine.

## Try it

```bash
cd anyon-lang
python3 cli.py examples/bell.anyon
python3 cli.py examples/ghz.anyon --shots 1000
python3 test_lang.py   # full verification suite
```
