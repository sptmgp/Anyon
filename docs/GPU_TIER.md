# GPU tier — scope and what's actually proven

This documents the tier-1 handoff: circuits above `GPU_HANDOFF_THRESHOLD`
qubits (default 20) route to a Redis-queued Python worker instead of running
inline in the Node process. Everything described here is **built and tested
end-to-end in this repo**, except the actual GPU execution — no GPU hardware
was available to validate `cupy`/`cuQuantum`, so that path is written but
unverified. That distinction matters and is called out explicitly below.

## What's proven right now

Running live in this repo (`gpu-worker/`, `backend/src/gpuQueue.js`,
`backend/src/simulate.js`):

1. A circuit above the qubit threshold gets a `202 {status:"queued", jobId}`
   response instead of an inline result.
2. The job is pushed onto a Redis list (`anyon:gpu:jobs`) as JSON.
3. A separate Python process (`gpu-worker/worker.py`) blocks on `BRPOP`,
   pops the job, runs it through `gpu-worker/engine.py`, and writes the
   result to a Redis key with a TTL.
4. The client polls `GET /api/simulate/jobs/:jobId` until `status: "done"`.

I ran this exact flow with a 5-qubit GHZ circuit (`|00000⟩` and `|11111⟩`
each at probability 0.5) through the real queue, with a real second process,
communicating only through Redis — not an in-process shortcut. Also caught
and fixed a real bug in that process: the Python redis client's socket
timeout was shorter than the BRPOP blocking timeout, which silently killed
the worker after its first job. Fixed by setting `socket_timeout=None` on
the client, since BRPOP's own timeout parameter already bounds each call.

## What's written but not GPU-validated

`gpu-worker/engine.py` is structured so the exact same code path runs on
either backend:

```python
try:
    import cupy as xp
    GPU_BACKEND = True
except ImportError:
    import numpy as xp
    GPU_BACKEND = False
```

Every gate application (`apply_single_qubit_gate`, `apply_cnot`, `apply_cz`)
is written against `xp`, so on a CUDA machine with `cupy` installed, it runs
on GPU with **zero code changes** — that's the actual reason to structure it
this way instead of numpy-only. I verified the numpy fallback path exhaustively
(Bell pair, GHZ state, shot sampling all match the already-verified Node
engine). I have not run the `cupy` path, because there's no GPU in this
environment. Two things that specifically need validation on real hardware
before calling this production-ready:

- **Memory transfer overhead.** `xp.asnumpy(state)` copies the full state
  vector off the GPU at the end of every circuit. For a 30-qubit circuit
  that's a 16 GB transfer — likely a bigger cost than the computation itself
  for shallow circuits. Worth profiling whether returning only sampled
  measurement outcomes (not the full amplitude table) makes sense above some
  qubit count.
- **cuQuantum's `cuStateVec` vs. hand-rolled cupy.** The bit-mask approach in
  `engine.py` is correct but not necessarily fast — NVIDIA's `cuStateVec`
  library (part of the cuQuantum SDK) has gate-application kernels tuned for
  this exact operation and will very likely outperform the generic
  boolean-indexing approach here. Swapping to `cuquantum-python`'s API
  directly (rather than raw cupy) is the natural next step once real GPU
  time is available to benchmark against.

## Job schema

```json
{
  "jobId": "uuid",
  "circuit": [ /* same column-based format as the Node engine */ ],
  "numQubits": 24,
  "shots": 1000,
  "submittedAt": "iso-8601",
  "ownerId": "uuid"
}
```

Result written to `anyon:gpu:result:{jobId}`:

```json
{
  "probabilities": [...],
  "phases": [...],
  "ms": 842.3,
  "numStates": 16777216,
  "backend": "cpu-numpy-fallback",
  "tier": "gpu-tier-cpu-fallback",
  "counts": {"000...0": 512, "111...1": 488}
}
```

Status key `anyon:gpu:status:{jobId}` cycles `queued → running → done|error`.

## Known simplifications worth flagging before scaling this up

- **Single worker, no concurrency control.** One `worker.py` process handles
  one job at a time. Running N workers against the same queue key gives you
  N-way concurrency for free (Redis lists are safe for this), but nothing
  here yet limits how many 30-qubit jobs can run simultaneously against a
  single GPU's memory — that's a real gap before this touches real users.
- **No job cancellation.** Once queued, a job runs to completion. A
  long-running accidental 34-qubit circuit has no kill switch.
- **No backpressure.** If the queue backs up, jobs just wait longer; there's
  no queue-depth limit or "system busy" response yet.
- **Redis is a single point of failure** for the GPU tier as configured
  (no persistence/replication set up). Fine for a first deploy, not fine
  once saved circuits and paying usage depend on it — pair with Redis
  persistence (AOF) or a managed Redis (Upstash, ElastiCache) before that
  matters.

None of these are hard problems, but they're real gaps, not just polish —
worth sequencing before "GPU tier" becomes "GPU tier under real load."
