# Competitive positioning — closing the gap for real

The comparison Anyon is being measured against (IBM, AWS Braket, BlueQubit)
mixes marketing claims with real constraints. Before chasing specific
numbers, worth separating which is which:

- IBM's "32 qubits" and AWS's "34 qubits" are stated capacities — plausible,
  in line with what a single high-end GPU or a small GPU cluster can hold.
- BlueQubit's "13x CPU / 230x GPU faster than AWS Braket" is BlueQubit's own
  comparison, published on their own site. It may well be true — cuStateVec
  is genuinely fast — but it's not something to take at face value or repeat
  as fact without reproducing it. The honest move is to benchmark Anyon
  against AWS Braket ourselves, under the same methodology, before making
  any comparable claim. Anything else is marketing, not engineering.

With that framing, here's what actually has to be built to compete on each
axis, not just claim to.

## Axis 1: Speed — the real gap is cuStateVec, not "having a GPU"

`gpu-worker/engine.py` today applies gates via bit-mask boolean indexing on
`cupy` arrays (if a GPU is present) or `numpy` (fallback, what's actually
been tested here). That's *correct* — verified against known quantum-state
identities — but it's the generic version, not the fast one.

NVIDIA's `cuStateVec` library (part of the cuQuantum SDK) ships CUDA kernels
written specifically for gate application on a state vector, avoiding the
overhead generic array indexing carries. This is almost certainly where
BlueQubit's GPU speed comes from. The concrete next step:

1. Swap `gpu-worker/engine.py`'s gate-application functions to call
   `cuquantum-python`'s `cuStateVec` bindings instead of raw `cupy` ops,
   behind the same `simulate()` interface so nothing upstream (the Node
   backend, the frontend) has to change.
2. **This needs to happen on real GPU hardware, not written blind here.**
   The `cuStateVec` API is a different shape from numpy (explicit handles,
   workspace descriptors, device memory management) — writing that code
   without any way to run or test it risks introducing exactly the kind of
   silent correctness bug this whole project has been careful to avoid.
   The responsible sequence is: rent GPU time (see `docs/PRICING.md` for
   real hourly rates), port the gate-application layer, and re-run
   `qml/test_qml.py`-style correctness checks (known states, gate
   identities) against the new backend before trusting any speed number
   that comes out of it.
3. Once that's done, benchmark against AWS Braket directly (same circuits,
   same qubit counts) — that's the only way to make an honest "Nx faster"
   claim instead of repeating someone else's marketing.

## Axis 2: Max qubits — matching 34 means multi-GPU state sharding

A single GPU tops out at 32 qubits (a 141GB+ card) per the real memory math
in `docs/GPU_TIER.md`. Beating AWS's 34 means splitting the state vector
across multiple GPUs — each holds a slice of the amplitude table, and gates
that touch qubits split across the partition boundary require the GPUs to
exchange data.

This is architecturally the same problem as **MPI-based distributed
simulation** — partition a large array across nodes, exchange boundary data
when an operation needs it (a "halo exchange" in classical HPC terms, the
same pattern behind the particle-collision and heat-equation MPI programs
looked at earlier in this conversation). Concretely for a state vector:

- Partition the 2^n amplitudes across N GPUs by the top few qubit bits.
- A gate on a qubit *within* a GPU's partition applies locally — no
  communication needed (this covers most gates in a typical circuit).
- A gate on one of the partitioning qubits needs each GPU to exchange its
  slice with exactly one other GPU (a pairwise swap, not all-to-all) —
  cheap compared to a generic distributed sum, structurally similar to a
  single MPI `Sendrecv` between rank pairs.
- NVIDIA's `cuStateVec` (via `cuquantum-python`'s multi-GPU APIs, or
  `custatevec`'s MPI/NCCL-based distributed extension) has this built in —
  the practical path is using that rather than hand-rolling MPI-over-CUDA
  from scratch.

This is real, scoped, non-trivial work — probably comparable in size to the
whole GPU-tier build already done, and it requires either multiple real
GPUs to test against or careful unit-testing of the partitioning logic in
isolation before ever touching hardware.

## Axis 3: Price — already structurally competitive, needs real numbers

Anyon's free-CPU-tier / paid-GPU-tier split already mirrors BlueQubit's
model, and the CPU tier's "zero queue" property is a genuine, already-proven
differentiator over IBM. What's still open (see `docs/PRICING.md`): actual
GPU-hardware benchmarking to replace the estimated cost figures with
measured ones, since pricing built on an unverified speed estimate isn't
pricing you can stand behind yet.

## Honest bottom line

Anyon can genuinely compete on **price and CPU-tier UX today** — that part
is tested and real. Competing on **raw speed and max qubit count** requires
the cuStateVec integration and multi-GPU sharding above, both of which need
real GPU hardware to build correctly and verify — not something to fake by
writing untested code and calling it done. That's the actual sequence:
rent GPU time → port to cuStateVec → benchmark honestly → then, and only
then, multi-GPU sharding for qubit-count parity.
