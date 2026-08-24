"""
Anyon QML — variational ansatz.

Builds a circuit as: [encoding layer] -> repeated [rotation layer + ring of
entangling CNOTs], matching the standard "hardware-efficient ansatz" pattern
used in PennyLane's StronglyEntanglingLayers / Qiskit's TwoLocal circuits.

The circuit format is exactly the column-list JSON that gpu-worker/engine.py
and backend/src/lib/quantumEngine.js already consume — this module produces
that same structure, just with some gate angles coming from trainable
parameters instead of being fixed at circuit-build time.
"""
import numpy as np

from encoding import encode_column


def init_params(n_qubits, n_layers, seed=0):
    """Random initial parameters: 2 angles (RY, RZ) per qubit per layer."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-np.pi, np.pi, size=(n_layers, n_qubits, 2))


def _entangling_column(n_qubits):
    """
    A ring of CNOTs (qubit i controls qubit i+1, wrapping around), applied
    greedily within a single column where qubits don't conflict. For
    n_qubits <= 3 this is a single column; for more qubits, not every pair
    fits in one column (each qubit can only be touched once per column), so
    this returns just the pairs that do fit — a known simplification, see
    qml/ROADMAP.md.
    """
    col = [None] * n_qubits
    for q in range(n_qubits):
        ctrl, target = q, (q + 1) % n_qubits
        if col[ctrl] is None and col[target] is None:
            col[ctrl] = {"type": "ctrl", "pairRow": target, "kind": "cnot"}
            col[target] = {"type": "target", "pairRow": ctrl}
    return col


def build_circuit(x_row, params, n_qubits):
    """
    x_row: preprocessed feature vector, length n_qubits
    params: array shape (n_layers, n_qubits, 2) -> [RY angle, RZ angle]
    """
    n_layers = params.shape[0]
    columns = [encode_column(x_row)]
    for layer in range(n_layers):
        ry_col = [{"type": "RY", "theta": float(params[layer, q, 0])} for q in range(n_qubits)]
        rz_col = [{"type": "RZ", "theta": float(params[layer, q, 1])} for q in range(n_qubits)]
        columns.append(ry_col)
        columns.append(rz_col)
        columns.append(_entangling_column(n_qubits))
    return columns
