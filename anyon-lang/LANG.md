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

## Loops and subroutines (added)

The language now supports `repeat` loops and reusable `def` subroutines:

```
def bell_pair(qa, qb) {
    H qa
    CNOT qa, qb
}

qubits 4
bell_pair q[0], q[1]
bell_pair q[2], q[3]
repeat 2 {
    H q[0]
}
```

Implemented as a macro-expansion pass (`expand.py`) that runs *before*
compilation — `def`/`repeat`/calls get flattened into the same plain gate
list the original compiler already consumed, so `compiler.py` required
**zero changes** to support this. That was a deliberate design choice to
avoid risking regressions in already-verified code.

Verified (`test_lang.py`):
- A `repeat 2 { H q[0] }` block correctly reproduces `H·H = I` (identity).
- A `bell_pair` subroutine called twice on independent qubit pairs produces
  exactly the four expected 0.25-probability peaks, not an approximation.
- Numeric parameters passed through a subroutine call (`rotate(theta)(qa)`)
  produce results that match calling the equivalent gate directly via the
  SDK, byte-for-byte.
- **Nested subroutine calls** (one `def` calling another) work and produce
  correct physics — tested with a `ghz3` subroutine built out of a
  `bell_pair` subroutine plus one more `CNOT`.
- Mutually-recursive definitions with no base case raise a clear,
  specific error (not a Python stack-overflow crash) — this needed a
  custom recursion-depth guard set below Python's own default limit so
  the informative error fires first.
- Referencing an undefined symbol inside a subroutine body, and calling a
  subroutine with the wrong number of qubit arguments, are both rejected
  with specific error messages at the right point (parse time vs.
  compile/expansion time respectively).

Three real bugs were caught and fixed while building this, worth naming
since debugging honestly is part of the point: the parser initially
required `qubits N` to appear before any `def`, which contradicted the
design's own examples; the grammar for a subroutine's parameter lists was
inconsistent (required two paren groups always, even with zero numeric
parameters); and the initial recursion-depth guard was set higher than
Python's own interpreter limit, so it never actually fired before a less
helpful native `RecursionError` did.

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
| Classical control flow (if/while on measurement results) | Yes | **Partial** — `if` on a single clbit equality works (see `DYNAMIC.md`); no `while`, no boolean combinations |
| Loops (repeat a gate pattern N times) | Yes | **Yes** — `repeat N { ... }`, expanded at compile time |
| Subroutines / custom gate definitions | Yes | **Yes** — `def name(params)(qubits) { ... }`, including nested calls |
| Measurement mid-circuit (not just at the end) | Yes | **Yes** — `measure q[i] -> c[j]`, real projective collapse (see `DYNAMIC.md`) |
| Classical registers / bit manipulation | Yes | No |
| Multiple qubit registers / named registers | Yes (`qubit[4] q;` style) | No — a single flat `q[i]` index space |
| Optimization/scheduling passes | Yes (transpilers) | No — one statement, one column, always |
| Standard library of common circuit patterns | Yes (Qiskit's circuit library) | No — only the example files in `examples/` |

None of these are small. Full classical control flow (arbitrary boolean
conditions, `while` loops, arithmetic on classical registers) is still a
real language-design undertaking beyond what's built — see `DYNAMIC.md` for
exactly what the current `if`-only, single-clbit version does and doesn't
cover. Loops and subroutines — the two items now checked off above —
turned out to be exactly the approachable case predicted here: a
compiler-only change (expand the AST before compilation), with zero
changes needed to the execution engine. Mid-circuit measurement, once
built, turned out to make classical control flow tractable too, since both
needed the same underlying shift from "compile to a fixed circuit" to
"run as a stochastic trajectory" — see `DYNAMIC.md` for the full story,
including a quantum-teleportation implementation as the correctness proof.

## Try it

```bash
cd anyon-lang
python3 cli.py examples/bell.anyon
python3 cli.py examples/ghz.anyon --shots 1000
python3 cli.py examples/subroutines.anyon --shots 1000
python3 test_lang.py   # full verification suite (13 tests)
```
