"""
Anyon dynamic circuits — mid-circuit measurement and classical control flow.

Everything built in anyon-lang/compiler.py so far compiles to a *static*
circuit: a fixed list of gates that always runs the same way. Real quantum
programs (and IBM's "dynamic circuits" feature, OpenQASM 3's classical
control flow, Q#'s if statements) need more than that — a qubit gets
measured mid-circuit, and *which gate runs next depends on the result*.
That's a fundamentally different execution model: instead of "compile once,
run the fixed circuit," each run (each "shot") is its own stochastic
trajectory, because measurement outcomes are genuinely random.

This module implements that trajectory model directly on top of the
already-verified gate-application primitives in gpu-worker/engine.py — no
new gate math, only new *control* logic (measurement collapse, branching).

Instruction format (a flat, possibly-nested list — this is a separate IR
from the static column format compiler.py produces, because branching
can't be represented as a fixed list of columns):

    {"op": "gate", "type": "H", "qubits": [0]}
    {"op": "gate", "type": "RX", "qubits": [0], "theta": 1.57}
    {"op": "gate", "type": "CNOT", "qubits": [0, 1]}   # [control, target]
    {"op": "gate", "type": "CZ", "qubits": [0, 1]}
    {"op": "measure", "qubit": 0, "clbit": 0}
    {"op": "if", "clbit": 0, "value": 1, "body": [ ...instructions... ]}
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gpu-worker"))
from engine import (  # noqa: E402
    gate_matrix, apply_single_qubit_gate, apply_cnot, apply_cz,
)


def _measure_and_collapse(state, qubit, rng):
    """Samples an outcome for `qubit` weighted by its marginal probability,
    then projects the state onto that outcome and renormalizes — this is
    literally what "measurement" means in the standard (Born rule +
    projective collapse) formulation of quantum mechanics, not an
    approximation of it."""
    size = state.shape[0]
    mask = 1 << qubit
    idx = np.arange(size)
    is_one = (idx & mask) != 0

    p1 = float(np.sum(np.abs(state[is_one]) ** 2))
    p1 = min(max(p1, 0.0), 1.0)  # guard tiny float drift outside [0,1]
    outcome = 1 if rng.random() < p1 else 0

    new_state = state.copy()
    if outcome == 1:
        new_state[~is_one] = 0
        norm = np.sqrt(p1) if p1 > 0 else 1.0
    else:
        new_state[is_one] = 0
        norm = np.sqrt(1 - p1) if p1 < 1 else 1.0
    new_state = new_state / norm
    return new_state, outcome


def _apply_gate_instr(state, instr, n_qubits):
    gtype = instr["type"]
    qubits = instr["qubits"]
    if gtype == "CNOT":
        return apply_cnot(state, qubits[0], qubits[1])
    if gtype == "CZ":
        return apply_cz(state, qubits[0], qubits[1])
    cell = {"type": gtype}
    if "theta" in instr:
        cell["theta"] = instr["theta"]
    matrix = gate_matrix(cell)
    return apply_single_qubit_gate(state, matrix, qubits[0])


def _execute(instructions, state, clbits, n_qubits, rng):
    for instr in instructions:
        op = instr["op"]
        if op == "gate":
            state = _apply_gate_instr(state, instr, n_qubits)
        elif op == "measure":
            state, outcome = _measure_and_collapse(state, instr["qubit"], rng)
            clbits[instr["clbit"]] = outcome
        elif op == "if":
            if clbits[instr["clbit"]] == instr["value"]:
                state = _execute(instr["body"], state, clbits, n_qubits, rng)
        else:
            raise ValueError(f"unknown instruction op: {op!r}")
    return state


def run_one_shot(instructions, n_qubits, n_clbits, rng):
    state = np.zeros(1 << n_qubits, dtype=np.complex128)
    state[0] = 1.0
    clbits = [None] * n_clbits
    final_state = _execute(instructions, state, clbits, n_qubits, rng)
    return final_state, clbits


def run_shots(instructions, n_qubits, n_clbits, shots=1000, seed=None):
    """Runs `shots` independent stochastic trajectories. Returns a dict of
    classical-register outcome tuples -> counts, e.g. {(0, 1): 512, (1, 1): 488}.
    Each trajectory is a genuinely separate quantum "experiment" — this is
    not the same computation replayed; the measurement outcomes (and
    therefore which 'if' branches fire) differ shot to shot, exactly like
    running the same program on real quantum hardware multiple times."""
    rng = np.random.default_rng(seed)
    counts = {}
    for _ in range(shots):
        _, clbits = run_one_shot(instructions, n_qubits, n_clbits, rng)
        key = tuple(clbits)
        counts[key] = counts.get(key, 0) + 1
    return counts
