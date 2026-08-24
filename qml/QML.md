# QML on Anyon — what's real, and what's missing vs. PennyLane/Qiskit-ML

## What's built and verified

- **Data upload**: `qml/encoding.load_csv()` reads a CSV, picks a binary
  label column, PCA-reduces numeric features down to however many qubits
  you're using, standardizes them, and scales to `[-pi, pi]`. Tested against
  a real CSV file end to end (`qml/test_qml.py::test_csv_upload_path`).
- **Angle encoding**: each feature becomes an RY rotation on its own qubit —
  the same first encoding PennyLane's and Qiskit's own tutorials teach.
- **A trainable variational ansatz**: alternating RY/RZ rotation layers +
  CNOT-ring entangling layers (`qml/ansatz.py`) — the same "hardware-
  efficient ansatz" shape as PennyLane's `StronglyEntanglingLayers` or
  Qiskit's `TwoLocal`.
- **Parameter-shift gradients**: exact analytic gradients computed the same
  way PennyLane/Qiskit compute them for real hardware (not backprop through
  a differentiable simulator — an actual `+pi/2`/`-pi/2` shift-and-evaluate
  rule). **Verified against numerical finite-difference gradients to
  7.5e-9** — this is the single most important correctness check, since a
  training loop can *look* like it's learning even with a wrong gradient
  (random search sometimes stumbles into good regions).
- **Adam optimizer + full training loop**: real gradient descent, not a
  toy — proven on two different real datasets:
  - A hard, non-linearly-separable dataset (`make_moons`): loss 1.50 → 0.53,
    accuracy 46.7% → 80.0% over 15 epochs.
  - An easy, linearly-separable one (`make_blobs`, and a real uploaded CSV):
    reaches 100% accuracy.

Every one of these numbers came from actually running the code in this
repo against the real simulator (`gpu-worker/engine.py`) — nothing here is
a projected or hand-typed result.

## What's missing for real parity with PennyLane/Qiskit-ML

Being direct about this, since "equivalent to existing software" is a real
bar and this doesn't clear all of it yet:

| Feature | PennyLane/Qiskit-ML | Anyon QML |
|---|---|---|
| Binary classification | Yes | **Yes** |
| Multi-class classification | Yes | No — would need multiple readout qubits or a one-vs-rest scheme |
| Regression | Yes | No — only the binary `<Z>` readout is wired up; a continuous-output readout is a small extension, not built |
| Amplitude encoding (2^n features in n qubits) | Yes | No — only angle encoding (1 feature/qubit), which caps you at however many qubits you have |
| Ansatz library (multiple templates) | Several (StronglyEntangling, TwoLocal, EfficientSU2, hardware-specific...) | One hardcoded ansatz shape |
| GPU/batched training | Yes (PennyLane's `default.qubit` + JAX/TF, Qiskit's Estimator primitives) | No — one sample at a time, one gradient at a time, on the CPU-fallback engine. This is the biggest real gap: training on more than a few dozen samples or more than ~2-3 qubits will be slow, because parameter-shift needs 2 simulate() calls per parameter per sample, and nothing here batches or GPU-accelerates that |
| Real quantum hardware backend | Yes (IBM Quantum, IonQ, etc.) | No — simulator only, as with the rest of Anyon |
| Autodiff integration (JAX/PyTorch) | Yes | No — the Adam optimizer here is hand-rolled, not integrated with a real autodiff framework |
| Web UI for uploading data / training | No (these are Python libraries, not web apps) | **Not yet** — `qml/` is a Python module today, not wired into the Anyon frontend/backend. See below. |

## What "equivalent" would actually require next, in priority order

1. **Batch the parameter-shift evaluations.** Right now each gradient step
   does `n_samples x n_params x 2` sequential `simulate()` calls. These are
   embarrassingly parallel (independent circuit evaluations) — running them
   concurrently (or on the GPU tier once that's benchmarked) is the single
   highest-leverage speedup, likely 10-50x depending on batch size.
2. **Multi-class / regression readouts.** Small, well-scoped additions:
   read out multiple qubits' expectation values instead of just qubit 0.
3. **A second ansatz option** (e.g. a linear-entangling variant vs. the
   current ring) so results aren't tied to one circuit shape.
4. **Web integration**: a `/api/qml/train` endpoint (upload CSV, pick
   qubits/layers/epochs, get back a loss/accuracy curve) and a frontend
   panel to visualize it — this is genuinely new work, not just exposing
   what exists, since training is a long-running job (more like the GPU
   tier's job-queue pattern than the instant `/api/simulate` endpoint).

None of this is small, but none of it is speculative either — it's the
same kind of concrete, scoped work as the GPU tier was.
