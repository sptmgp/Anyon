# Anyon

Instant, in-browser-feeling quantum circuit simulation with accounts and
saved circuits — no job queue, no per-task billing friction to get started.

```
anyon/
├── backend/     Express API: auth, saved circuits, simulation engine
├── frontend/    Branded circuit-builder UI (plain HTML/JS, no build step)
├── gpu-worker/  Python worker for the GPU tier (20+ qubit circuits)
├── qml/         Quantum machine learning: data upload, training, gradients
├── docs/        Architecture, GPU-tier scope, and pricing model
```

## Quick start (local)

### 1. Backend

```bash
cd backend
npm install
cp .env.example .env        # edit JWT_SECRET before deploying anywhere real
npm run prisma:migrate      # creates dev.db (SQLite) and applies the schema
npm run dev                 # starts the API on http://localhost:4000
```

Health check: `curl http://localhost:4000/api/health` → `{"status":"ok",...}`

> **Note on Prisma**: `prisma:migrate` needs to download engine binaries from
> `binaries.prisma.sh` the first time — this requires normal internet access.
> (If you're running this inside a network-restricted sandbox, that host may
> not be reachable; it works fine on a normal machine, CI runner, or hosting
> provider.)

### 2. Frontend

The frontend is a single static HTML file — no build step required.

```bash
cd frontend
npx serve .        # or just open index.html directly in a browser
```

By default it talks to `http://localhost:4000/api`. To point it at a
different backend (e.g. once deployed), set `window.ANYON_API_BASE` before
the script runs, e.g. add to `index.html`:

```html
<script>window.ANYON_API_BASE = "https://api.yourdomain.com/api";</script>
```

### 3. Try it

1. Sign up with any email/password (min 8 characters).
2. The circuit builder loads with a pre-built Bell pair (H + CNOT).
3. Click a gate, then click a wire to place it. Click "Run on Anyon" to
   recompute the probability spectrum.
4. Name your circuit and hit "Save" — it'll show up under Saved circuits,
   reloadable any time you log back in.

## GPU tier (20+ qubit circuits)

Circuits at or below `GPU_HANDOFF_THRESHOLD` (default 20 qubits) run inline
in the Node backend, sub-second. Above that, `/api/simulate` hands the job
off to a Redis-queued Python worker instead of blocking the request:

```bash
# 1. Redis (job queue)
redis-server --daemonize yes   # or `apt-get install redis-server` first

# 2. Python worker
cd gpu-worker
pip install -r requirements.txt
python3 worker.py               # runs on CPU (numpy) unless cupy + a GPU are present

# 3. Backend env
# in backend/.env, set:
#   REDIS_URL=redis://localhost:6379/0
#   GPU_HANDOFF_THRESHOLD=20
```

The client gets back `{"status":"queued","jobId":"..."}` for a large circuit
and polls `GET /api/simulate/jobs/:jobId` until `status:"done"`. This whole
path — Node → Redis → Python worker → back — was tested end-to-end with a
real 5-qubit GHZ circuit; see `backend/test/smoke_gpu.js`.

**What's real vs. what needs GPU hardware to confirm:** the worker runs on
CPU (numpy) today and produces verified-correct results. It will run
unchanged on a CUDA GPU if `cupy` is installed (see the commented-out lines
in `gpu-worker/requirements.txt`), but that path hasn't been benchmarked on
real hardware — see `docs/GPU_TIER.md` for exactly what's proven vs.
estimated, and `docs/PRICING.md` for the cost model built on top of it.

## Quantum machine learning (upload your own data)

`qml/` lets you upload classical data (a CSV) and train an actual
variational quantum circuit on it — angle encoding, a trainable ansatz,
parameter-shift gradients, and an Adam optimizer loop, the same building
blocks PennyLane/Qiskit-ML use.

```bash
cd qml
pip install -r requirements.txt
python3 test_qml.py     # runs the full verification suite (see below)
```

Try it on your own data:

```python
from encoding import load_csv
from ansatz import init_params
from train import train

X, y, info = load_csv("your_data.csv", label_column="outcome", n_qubits=2)
params = init_params(n_qubits=2, n_layers=2, seed=0)
trained_params, history = train(X, y, params, n_qubits=2, epochs=25, lr=0.2)
print(history["accuracy"][-1])  # final training accuracy
```

Your label column must be binary (two classes) — see `qml/QML.md` for why,
and for the honest list of what's still missing versus a real QML framework
(multi-class, GPU-batched training, a web UI for this — it's a Python
module today, not yet wired into the Anyon frontend/backend).

**What's actually verified, not just claimed:** `qml/test_qml.py` checks the
parameter-shift gradient against a numerical finite-difference gradient
(agrees to 7.5e-9 — this is the check that catches a *wrong* gradient that
would otherwise look fine), and confirms real training runs reduce loss and
improve accuracy on both a hard (non-linearly-separable) and easy dataset,
including a real uploaded CSV file end to end.

## Deploying for real

- **Database**: switch `backend/prisma/schema.prisma` datasource `provider`
  from `"sqlite"` to `"postgresql"`, and point `DATABASE_URL` at a real
  Postgres instance (Supabase, Neon, Render, RDS all work).
- **Backend hosting**: any Node host works (Render, Railway, Fly.io, a VPS).
  Set `JWT_SECRET` to a long random value and `CORS_ORIGIN` to your actual
  frontend domain.
- **Frontend hosting**: it's a static file — Vercel, Netlify, Cloudflare
  Pages, or just serve it from the Express backend itself (there's a
  `express.static` line in `backend/src/index.js` already wired for a
  single-server deploy — build/copy `frontend/` into `frontend/dist/`).

## What's real vs. what's roadmap

Everything in this repo runs and was tested (see `backend/test/smoke.js` for
an end-to-end auth + save + simulate + delete run, and the engine's own gate
identities checked against known results). What's **not** built yet is the
GPU tier for 25+ qubit circuits — see `docs/ARCHITECTURE.md` for the concrete
plan on that, since it's genuinely separate infrastructure (a Python
cuQuantum/qsim worker), not just more of this codebase.
