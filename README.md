# Anyon

A dense state-vector quantum circuit simulator with a variational quantum
machine learning pipeline on top — built with the same rigor a physics
simulation should have: every numerical claim below is backed by a test
you can run yourself, not asserted.

## Correctness — verified, not assumed

Simulating quantum mechanics wrong is easy to do silently: a bug can
produce plausible-looking, non-physical output (probabilities that don't
sum to 1, a gradient that happens to point roughly the right way by
accident) that passes a casual glance. Every core numerical claim here is
checked against an independent ground truth:

- **State evolution** verified against known closed-form results: a Bell
  pair (`H` + `CNOT`) produces exactly 0.5 probability on `|00⟩` and `|11⟩`;
  a GHZ state extends this to 3+ qubits; `H·H = I` and `X·X = I` (gate
  involution); `Y` and `S` verified unitary (`U†U = I`) directly.
- **Two independent implementations agree**: the gate-application engine
  exists in both JavaScript (`backend/src/lib/quantumEngine.js`, used for
  the ≤20-qubit interactive tier) and Python/NumPy
  (`gpu-worker/engine.py`, used for the queued larger-circuit tier) — both
  were run against the same Bell-pair and GHZ-state test cases and produce
  identical results to floating-point precision.
- **QML gradients verified against finite differences**: the
  parameter-shift rule implementation (`qml/gradients.py`) is checked
  against a numerical finite-difference gradient on the same circuit —
  they agree to **7.5e-9**. This is the check that would catch a
  plausible-looking but wrong gradient; a training loop can appear to
  learn even when the underlying gradient computation is broken, so
  agreement with training accuracy alone isn't sufficient evidence.
- **Real (not synthetic-only) end-to-end runs**: the QML training loop was
  run against an uploaded CSV file, not just `sklearn` toy data, confirming
  the full path (CSV → PCA/standardization → angle encoding → training)
  works on data it wasn't specifically tuned for.

Run the verification yourself:

```bash
cd backend && npm install && JWT_SECRET=test node test/smoke.js
cd ../qml && pip install -r requirements.txt && python3 test_qml.py
```

## What's implemented

**Simulator core** — dense state-vector simulation (complex128 amplitudes),
a universal-enough gate set for demonstrating standard circuits: `H, X, Y,
Z, S, S†, T, T†` (fixed single-qubit gates), `RX, RY, RZ` (parameterized
rotations), and `CNOT, CZ` (two-qubit entangling gates). Supports up to 24
qubits inline (sub-second) and up to 32 qubits via a queued tier — that
32-qubit ceiling is derived from actual GPU memory constraints (a
141GB+-VRAM card), not an arbitrary number; see `docs/GPU_TIER.md`.

**Quantum machine learning** (`qml/`) — a variational quantum classifier:
angle encoding of classical features (Mitarai et al., 2018), a
hardware-efficient variational ansatz (alternating rotation + entangling
layers), and the parameter-shift rule for exact analytic gradients on
quantum circuits (Mitarai et al., 2018; Schuld et al., 2019), trained with
Adam. Demonstrated learning on both a linearly-separable and a
non-linearly-separable (moons) dataset, plus a real uploaded CSV.

**Distributed compute tier** (`gpu-worker/`) — circuits above the inline
qubit threshold hand off to a Redis-queued Python worker, tested end-to-end
(Node → Redis → Python → back) with a verified 5-qubit GHZ result. The
GPU/`cupy` code path is architecturally in place but has not been run on
real GPU hardware — that distinction is stated explicitly in
`docs/GPU_TIER.md` rather than implied.

**A real language + SDK** (`anyon-lang/`) — a lexer, recursive-descent
parser, and compiler for a small circuit-description language (`.anyon`
files), plus a Qiskit-style Python SDK (`Circuit(2).h(0).cnot(0, 1)`) that
builds the identical underlying representation. Supports `repeat` loops and
reusable `def` subroutines (including nested calls), expanded at compile
time via a macro-expansion pass that required zero changes to the
already-verified compiler. Also supports **dynamic circuits** — mid-circuit
measurement and classical control flow (`measure q[i] -> c[j]`, `if c[j]
== v { ... }`) — proven correct by implementing the actual quantum
teleportation protocol and matching its exact theoretical statistics, with
a negative control confirming the classical corrections are load-bearing
(remove them and the result correctly degrades to noise). See
`anyon-lang/LANG.md` and `anyon-lang/DYNAMIC.md` for the grammar and an
honest comparison against OpenQASM/Q# — still missing `while` loops and
boolean-combined conditions, stated plainly.

## Honest limitations

Worth stating plainly rather than leaving implicit:

- **No noise model.** This is ideal/noiseless simulation only. Modeling
  decoherence or gate errors (density matrices, Kraus operators) is a
  separate, larger effort — density matrices scale as 4^n, not 2^n.
- **No real quantum hardware backend.** Simulator only, like the rest of
  this space at small scale (IBM/AWS/BlueQubit all also offer real hardware
  access alongside simulation; this project doesn't).
- **QML is binary classification only** — no multi-class or regression
  readout yet, and no batching/GPU acceleration for the training loop
  itself (see `qml/QML.md`).
- **GPU path unbenchmarked on real hardware** — see `docs/GPU_TIER.md` and
  `docs/COMPETITIVE_POSITIONING.md` for exactly what would need to happen
  (a `cuStateVec` port, tested on rented GPU time) before making any
  speed claim.

## Repository structure

```
anyon/
├── backend/     Express API: auth, saved circuits, simulation engine (JS)
├── frontend/    Circuit-builder UI (plain HTML/JS, no build step)
├── gpu-worker/  Python worker for the queued/GPU tier (20+ qubit circuits)
├── qml/         Quantum machine learning: encoding, ansatz, gradients, training
├── anyon-lang/  Circuit description language (.anyon files) + Python SDK
├── docs/        Architecture, GPU-tier scope, pricing, competitive analysis
```

## Quick start (local)

```bash
# Backend
cd backend
npm install
cp .env.example .env
npm run prisma:migrate
npm run dev                 # http://localhost:4000

# Frontend (separate terminal)
cd frontend && npx serve .

# GPU/queue tier (optional, separate terminal)
redis-server --daemonize yes
cd gpu-worker && pip install -r requirements.txt && python3 worker.py

# QML (separate terminal)
cd qml && pip install -r requirements.txt && python3 test_qml.py

# Circuit language + SDK (separate terminal)
cd anyon-lang
python3 cli.py examples/bell.anyon
python3 test_lang.py

# Dynamic circuits: mid-circuit measurement + classical control flow
python3 cli_dynamic.py examples/teleportation.anyon --shots 4000
python3 test_dynamic.py
python3 test_dynamic_lang.py
```

Full setup detail, deployment notes, and the GPU-tier/pricing/competitive
docs are in `docs/`.

## References

- Mitarai, K., Negoro, M., Kitagawa, M., & Fujii, K. (2018). Quantum
  circuit learning. *Physical Review A*, 98(3), 032309.
- Schuld, M., Bergholm, V., Gogolin, C., Izaac, J., & Killoran, N. (2019).
  Evaluating analytic gradients on quantum hardware. *Physical Review A*,
  99(3), 032331.
