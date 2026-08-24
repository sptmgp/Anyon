# GPU tier — cost model & pricing

Two separate things below: what compute actually costs (grounded in real
measurements + current market rates), and what to charge (a judgment call,
not a fact — treat the suggested tiers as a starting point to pressure-test,
not a conclusion).

## 1. What's measured vs. what's estimated

**Measured, in this repo, on CPU (no GPU available in this environment):**

| Qubits | 50-gate circuit, total | Per gate |
|---|---|---|
| 16 | 61 ms | 1.23 ms |
| 20 | 1,135 ms | 22.7 ms |
| 24 | 43,201 ms (43.2 s) | 864 ms |

This scales almost exactly as expected: each gate application is O(2^n), so
+4 qubits ≈ 16x more work, and the measured ratios (1.23 → 22.7 → 864 ms)
track that closely. Extrapolating the same curve, a 28-qubit circuit would
be roughly 16x slower again (~13.8 s/gate), and 30 qubits another ~4x on top
of that (~55 s/gate) — a 50-gate circuit at 30 qubits would take on the
order of **45+ minutes on a single CPU core**. That extrapolation is *why*
a GPU tier matters, not a nice-to-have: past ~24–26 qubits, CPU simulation
stops being a product people would wait for.

**Estimated, not measured:** GPU speedup over this single-core CPU numpy
baseline. Dense state-vector gate application is embarrassingly parallel —
industry state-vector simulators (qsim, cuQuantum) commonly report 50–200x
speedups over a single CPU core for exactly this kind of workload, but I
have not run this specific code on a GPU to confirm where in that range it
lands. Treat the "estimated GPU cost" column below as a planning number to
validate with real benchmarking (see `docs/GPU_TIER.md`) before it goes into
a pricing page anyone can hold you to.

## 2. Memory ceiling by GPU (real math, not estimated)

Dense state vector = 16 bytes/amplitude (complex128). The in-place gate
application in `engine.py` peaks at roughly 1.5x the base state size during
a gate call (base array + two half-size temporaries).

| Qubits | Base state | Peak working memory | Fits on |
|---|---|---|---|
| 28 | 4.3 GB | 6.4 GB | any 8GB+ GPU |
| 30 | 17.2 GB | 25.8 GB | any 40GB+ GPU (A100 40GB, etc.) |
| 31 | 34.4 GB | 51.5 GB | 80GB GPU (A100/H100 80GB) |
| 32 | 68.7 GB | 103 GB | 141GB+ GPU (H200) or 192GB B200 |
| 33 | 137 GB | 206 GB | exceeds even a single B200 — needs multi-GPU sharding (not built) |

This is why `MAX_QUBITS_GPU_TIER = 32` in `engine.py`, not a round number —
it's the actual ceiling for a single top-end GPU, not an arbitrary limit.

## 3. Current GPU cloud rates (checked August 2026 — recheck before relying on these)

The GPU rental market moved a lot this year; one market scan found a **13.8x
spread** between the cheapest and priciest provider for the identical H100
SKU. These are representative on-demand, mid-market figures, not the floor
or ceiling:

| GPU | VRAM | On-demand $/hr (representative) | Spot/marketplace $/hr |
|---|---|---|---|
| A100 80GB | 80GB | ~$1.20–1.40 | ~$0.60–0.90 |
| H100 SXM | 80GB | ~$2.50–2.70 | ~$1.10–1.50 |
| H200 | 141GB | ~$3.50–4.50 (less standardized) | — |
| B200 | 192GB | ~$5.50–6.00 | ~$2.10 |

Sources: RunPod, Lambda, Spheron, and IntuitionLabs pricing pages/scans,
Aug 2026. Hyperscalers (AWS/Azure/GCP) run 2–5x these figures for equivalent
hardware and aren't the right comparison for a cost-sensitive product.

## 4. Estimated cost per simulation

Using H100 SXM on-demand (~$2.69/hr = $0.00075/sec) as the working rate, and
the *estimated* (not measured) GPU speedup of 50–100x over the CPU baseline:

| Qubits | Est. GPU time, 50-gate circuit | Est. cost per simulation |
|---|---|---|
| 24 | ~0.4–0.9 s | ~$0.0003–0.0006 |
| 28 | ~7–14 s | ~$0.005–0.010 |
| 30 | ~28–55 s | ~$0.021–0.041 |
| 32 | ~110–220 s | ~$0.083–0.165 |

Two things this table does *not* include, both of which matter more than
the compute itself in practice:

- **Idle GPU time.** A dedicated worker sitting idle between jobs still
  costs the full hourly rate. Serverless-billed GPU (RunPod Serverless,
  Modal) charges only for active seconds, at a per-second premium over
  dedicated — the better choice until utilization is high enough that a
  dedicated instance's idle cost is lower than the premium.
- **Cold start.** Loading a 30-qubit circuit onto a fresh GPU context has
  fixed overhead (CUDA init, memory allocation) independent of qubit count —
  likely low single-digit seconds. That's a bigger fraction of total latency
  for a 24-qubit job than a 32-qubit one.

## 5. Suggested pricing structure (a starting point, not a recommendation to just adopt)

| Tier | Qubits | Price | Rationale |
|---|---|---|---|
| **Free** | ≤20 | $0 | Runs on the existing Node/CPU tier — genuinely free to serve at scale (sub-ms per simulation, no GPU involved) |
| **Pro** | ≤28 | Flat subscription (e.g. $15–25/mo) with a monthly simulation quota | Covers the ~$0.005–0.01/sim range with comfortable margin even at heavy individual use |
| **Pay-as-you-go** | 29–32 | Metered, e.g. $0.10–0.25 per simulation | Priced above the ~$0.02–0.17 estimated cost range to cover idle time, cold starts, and margin — this is the range that most needs real benchmarking before it's final |

The free tier's ceiling at 20 qubits isn't arbitrary either — it's exactly
`GPU_HANDOFF_THRESHOLD` in `backend/src/simulate.js`, so "free" already maps
to "never touches the GPU cost line" by construction.

## 6. Before this becomes an actual price sheet

1. **Benchmark on real GPU hardware.** Everything past section 2 rests on an
   estimated speedup factor. That's the single highest-value next step —
   it could move every number in section 4 and 5 by 2x in either direction.
2. **Model utilization, not just per-job cost.** A GPU that's 10% utilized
   costs 10x per job what one at 90% utilization does. Pricing needs an
   assumed utilization curve, which depends on how many users you actually
   have — impossible to nail down before launch, worth revisiting after the
   first month of real usage data.
3. **Watch the spread.** The 13.8x provider-price spread found in this
   research means the difference between "cheap" and "expensive" GPU supply
   is itself a lever — multi-provider or spot-instance sourcing could matter
   more to margin than any pricing-tier decision above.
