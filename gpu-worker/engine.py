"""
Anyon GPU-tier simulation engine.

Same algorithm as backend/src/lib/quantumEngine.js (bit-mask gate application),
ported to a vectorized numpy implementation. The array backend is swappable:
if cupy is installed and a GPU is present, all the same code runs on GPU with
zero changes — that's the actual point of writing it this way instead of a
pure-Python loop.

No GPU is required to use this file: it silently falls back to numpy, which
is what makes it possible to test and validate the logic in any environment
(including this repo's CI) before ever touching real GPU hardware.
"""
import time

try:
    import cupy as xp  # type: ignore
    GPU_BACKEND = True
except ImportError:
    import numpy as xp
    GPU_BACKEND = False

import numpy as np

SQRT2_INV = 1 / np.sqrt(2)

FIXED_GATES = {
    "H": np.array([[SQRT2_INV, SQRT2_INV], [SQRT2_INV, -SQRT2_INV]], dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    "S": np.array([[1, 0], [0, 1j]], dtype=np.complex128),
    "SDG": np.array([[1, 0], [0, -1j]], dtype=np.complex128),
    "T": np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=np.complex128),
    "TDG": np.array([[1, 0], [0, np.exp(-1j * np.pi / 4)]], dtype=np.complex128),
}


def _rx(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)


def _ry(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def _rz(theta):
    return np.array([[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]], dtype=np.complex128)


def gate_matrix(cell):
    t = cell["type"]
    if t in FIXED_GATES:
        return FIXED_GATES[t]
    theta = cell.get("theta", np.pi / 2)
    if t == "RX":
        return _rx(theta)
    if t == "RY":
        return _ry(theta)
    if t == "RZ":
        return _rz(theta)
    raise ValueError(f"Unknown gate type: {t}")


# Dense state-vector memory is 16 bytes/amplitude (complex128), and the
# in-place gate application below needs roughly 1.5x that as working peak
# (base state + two half-size temporaries during a gate application).
# 31 qubits -> ~51.5GB peak, fits comfortably on an 80GB H100/A100.
# 32 qubits -> ~103GB peak, needs a 141GB H200 or 192GB B200.
# 33+ qubits -> 200GB+ peak, exceeds even a single B200; would need
# multi-GPU state sharding, which is not implemented here. Set the ceiling
# at 32 to match what a single top-end GPU can actually hold, rather than
# an arbitrary round number.
MAX_QUBITS_GPU_TIER = 32


def apply_single_qubit_gate(state, matrix, qubit):
    # In-place update: i_idx and j_idx are complementary and together cover
    # every index in the state exactly once, so every element gets
    # overwritten — there is no need to allocate a second full-size array
    # first (state.copy()) before writing. Reading a=state[i_idx] and
    # b=state[j_idx] via fancy indexing already copies just those two
    # half-size slices, so this reduces peak memory from ~3x the state size
    # (original + copy + the two halves) to ~1.5x (state + the two halves).
    # That difference is the gap between fitting 30 vs. ~31-32 qubits in a
    # given GPU's VRAM — worth fixing before it becomes a real cost story.
    size = state.shape[0]
    stride = 1 << qubit
    idx = xp.arange(size)
    mask = (idx & stride) == 0
    i_idx = idx[mask]
    j_idx = i_idx | stride
    a = state[i_idx]
    b = state[j_idx]
    state[i_idx] = matrix[0, 0] * a + matrix[0, 1] * b
    state[j_idx] = matrix[1, 0] * a + matrix[1, 1] * b
    return state


def apply_cnot(state, ctrl_qubit, target_qubit):
    # Most amplitudes are untouched by a CNOT (only where the control bit is
    # set do we swap), so this only ever reads/writes the affected subset —
    # no full-array copy at any point.
    size = state.shape[0]
    c_mask = 1 << ctrl_qubit
    t_mask = 1 << target_qubit
    idx = xp.arange(size)
    flipped = idx ^ t_mask
    condition = ((idx & c_mask) != 0) & (idx < flipped)
    i_idx = idx[condition]
    j_idx = flipped[condition]
    tmp = state[i_idx].copy()
    state[i_idx] = state[j_idx]
    state[j_idx] = tmp
    return state


def apply_cz(state, qubit_a, qubit_b):
    size = state.shape[0]
    mask_a = 1 << qubit_a
    mask_b = 1 << qubit_b
    idx = xp.arange(size)
    condition = ((idx & mask_a) != 0) & ((idx & mask_b) != 0)
    state[condition] = -state[condition]
    return state


def simulate(circuit, num_qubits):
    """
    circuit: list of columns; each column is a list (len num_qubits) of
    cell-or-None, matching the exact JSON shape produced by the frontend
    and the Node engine:
      {"type": "H"|"X"|...|"RX"(+theta), ...}
      {"type": "ctrl", "pairRow": int, "kind": "cnot"|"cz"}
      {"type": "target", "pairRow": int}
    """
    if not (1 <= num_qubits <= MAX_QUBITS_GPU_TIER):
        raise ValueError(f"numQubits must be between 1 and {MAX_QUBITS_GPU_TIER}")

    t0 = time.perf_counter()
    size = 1 << num_qubits
    state = xp.zeros(size, dtype=xp.complex128)
    state[0] = 1.0

    for column in circuit:
        handled = set()
        for row in range(num_qubits):
            cell = column[row] if row < len(column) else None
            if cell is None or row in handled:
                continue
            if cell["type"] == "ctrl":
                if cell.get("kind") == "cz":
                    state = apply_cz(state, row, cell["pairRow"])
                else:
                    state = apply_cnot(state, row, cell["pairRow"])
                handled.add(row)
                handled.add(cell["pairRow"])
            elif cell["type"] == "target":
                if row not in handled:
                    state = apply_cnot(state, cell["pairRow"], row)
                    handled.add(row)
                    handled.add(cell["pairRow"])
            else:
                state = apply_single_qubit_gate(state, xp.asarray(gate_matrix(cell)), row)
                handled.add(row)

    # bring back to host memory (no-op if already numpy)
    if GPU_BACKEND:
        state_host = xp.asnumpy(state)
    else:
        state_host = state

    elapsed_ms = (time.perf_counter() - t0) * 1000
    probabilities = np.abs(state_host) ** 2
    phases = np.angle(state_host)
    return {
        "amplitudes": state_host,
        "probabilities": probabilities,
        "phases": phases,
        "ms": elapsed_ms,
        "numStates": size,
        "backend": "gpu-cupy" if GPU_BACKEND else "cpu-numpy-fallback",
    }


def sample(probabilities, shots):
    counts = {}
    outcomes = np.random.choice(len(probabilities), size=shots, p=probabilities / probabilities.sum())
    n_qubits = int(np.log2(len(probabilities)))
    for o in outcomes:
        key = format(int(o), f"0{n_qubits}b")
        counts[key] = counts.get(key, 0) + 1
    return counts
