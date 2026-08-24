# Anyon — architecture & scaling plan

## Where this stands today

This repo is a working two-tier system:

- **Frontend** (`/frontend`): branded circuit builder. Auth (login/signup), a
  drag-and-click gate grid, live probability spectrum (bar height = probability,
  color = phase), and per-user saved circuits.
- **Backend** (`/backend`): Express API with JWT auth, a Prisma-modeled database
  (SQLite by default, swap to Postgres for production), and a dependency-free
  complex-number state-vector engine (`src/lib/quantumEngine.js`) that supports
  H, X, Y, Z, S, S†, T, T†, RX, RY, RZ, CNOT, and CZ, up to **24 qubits**
  (~256 MB state vector — the practical ceiling for dense simulation on a
  single machine's RAM).

This is a real simulator, not a mockup: gate math was verified against known
identities (H·H = I, X·X = I, Bell-pair and GHZ-state probabilities, unitarity
of Y/S) — see `backend/test/smoke.js` for the runnable proof.

## The three tiers, and why they exist

| Tier | Qubit range | Method | Latency | Status |
|---|---|---|---|---|
| **0 — Dense CPU** | 1–24 | Full state-vector, plain JS | sub-ms to ~1s | **Built** |
| **1 — Dense GPU** | 20–34 | Same state-vector math, executed on GPU (cuQuantum / qsim) | ~seconds | Roadmap |
| **2 — Tensor network** | 30–100+ (low-entanglement circuits only) | Contract a tensor network instead of storing the full state | varies with circuit structure | Roadmap |

Dense simulation cost is inherently exponential — every qubit doubles the
state vector. That ceiling is real for **any** simulator, including IBM's,
AWS's, and BlueQubit's; there's no way around it for arbitrary circuits. The
competitive differentiation isn't "we beat the exponential" — nobody does —
it's **removing the operational latency around it**: no job queue, no
submit-and-poll loop, and (once Tier 1 exists) an invisible handoff from CPU
to GPU instead of a manual "which backend do I pick" decision.

## Tier 1: GPU backend (next build)

Plan, roughly in build order:

1. **Isolate the simulate call behind a queue-worker interface.** Right now
   `POST /api/simulate` runs synchronously in the request. Behind a qubit
   threshold (say, >20), route to a job queue (BullMQ/Redis is a common
   choice) instead of blocking the HTTP response.
2. **Worker process**: a Python service using `cupy` + NVIDIA's cuQuantum
   SDK (`cuquantum-python`), or Google's `qsim` via `qsimcirq`, running on a
   GPU-backed instance. The Node backend and Python worker communicate over
   the same job queue.
3. **Client experience stays identical.** The frontend already calls one
   `/api/simulate` endpoint; the response gains a `status: "queued"` /
   `"running"` / `"done"` field and the UI polls or subscribes over a
   WebSocket. From the user's side, a 22-qubit circuit just takes a bit
   longer than a 10-qubit one — never a "submit job to a different system."
4. **Cost control**: GPU time is the expensive resource. Meter it per
   simulation (qubits × depth is a reasonable proxy) and gate it behind
   either a paid tier or a fair-use daily quota on the free tier.

## Tier 2: Tensor-network fallback

For circuits that don't need the full 2^n amplitude table — many real
algorithms (QAOA on sparse graphs, certain error-correction codes, shallow
circuits) have limited entanglement — a tensor-network contraction (e.g. via
`quimb` or `cotengra` in Python) can simulate qubit counts that would be
impossible to hold as a dense vector. This is circuit-dependent: it's a
fallback path offered when the contraction cost estimate is favorable, not a
universal replacement for Tier 0/1.

## Non-goals (for now)

- **Real quantum hardware access.** This is a simulator platform, not a QPU
  provider. Nothing here talks to physical qubits.
- **Noise modeling / error correction simulation.** The current engine is
  ideal (noiseless) state-vector only. Adding a noise-channel model (Kraus
  operators, density matrices) is a separate, larger effort and roughly
  doubles the math complexity (density matrices scale as 4^n, not 2^n).
