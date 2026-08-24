"""
Anyon QML — gradients via the parameter-shift rule.

This is the same technique PennyLane and Qiskit use under the hood for
gradients on real quantum hardware (where you can't backprop through a
physical device, only evaluate it) — and it's exact, not an approximation,
for the RX/RY/RZ gates as defined in engine.py (they use the theta/2
convention, i.e. generator eigenvalues +-1, which is exactly the case the
+-pi/2 shift rule requires).

Because the ansatz circuit differs per parameter-shift evaluation but not
per sample structure, this recomputes the full state vector twice (once
shifted +pi/2, once -pi/2) per parameter per sample — the same cost model
real parameter-shift training has. It's why this only scales to small
qubit/parameter counts on a laptop; see qml/ROADMAP.md.
"""
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gpu-worker"))
from engine import simulate  # noqa: E402

from ansatz import build_circuit

SHIFT = np.pi / 2


def expval_z0(probabilities, n_qubits):
    """<Z> on qubit 0: +1 if bit0=0, -1 if bit0=1, weighted by probability."""
    total = 0.0
    for idx, p in enumerate(probabilities):
        bit0 = idx & 1
        total += p * (1.0 if bit0 == 0 else -1.0)
    return total


def forward(x_row, params, n_qubits):
    circuit = build_circuit(x_row, params, n_qubits)
    result = simulate(circuit, n_qubits)
    return expval_z0(result["probabilities"], n_qubits)


def parameter_shift_gradient(x_row, params, n_qubits, y_target):
    """
    Returns (loss, grad) for a single sample under MSE loss:
        loss = (expval - y)^2
        d(loss)/d(theta) = 2*(expval - y) * d(expval)/d(theta)
        d(expval)/d(theta) = [expval(theta+pi/2) - expval(theta-pi/2)] / 2
    """
    expval = forward(x_row, params, n_qubits)
    loss = (expval - y_target) ** 2

    grad = np.zeros_like(params)
    it = np.nditer(params, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        params_plus = params.copy()
        params_plus[idx] += SHIFT
        params_minus = params.copy()
        params_minus[idx] -= SHIFT

        e_plus = forward(x_row, params_plus, n_qubits)
        e_minus = forward(x_row, params_minus, n_qubits)
        d_expval = (e_plus - e_minus) / 2.0
        grad[idx] = 2.0 * (expval - y_target) * d_expval

    return loss, grad, expval
