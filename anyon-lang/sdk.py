"""
Anyon SDK — a Qiskit-style Python API for building circuits, sitting on
top of the same compiled circuit format the .anyon language compiles to.

Two ways to end up with an equivalent circuit:
    1. Write .anyon source and call Circuit.from_file(path)
    2. Build it with Python method calls: Circuit(2).h(0).cnot(0, 1)

Both paths produce identical circuit JSON — verified in test_lang.py by
building the same circuit both ways and checking the compiled output (and
simulated results) match exactly.
"""
import os
import sys

from parser import parse_source, ParseError
from expand import expand_program
from compiler import compile_program, CompileError
from lexer import LexError

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "gpu-worker"))
from engine import simulate, sample  # noqa: E402


class Circuit:
    def __init__(self, num_qubits):
        if num_qubits < 1:
            raise ValueError("num_qubits must be >= 1")
        self.num_qubits = num_qubits
        self.columns = []  # list of columns, each a list of len num_qubits

    # ---- fixed single-qubit gates ----
    def _add_fixed(self, gate_type, q):
        self._check_qubit(q)
        col = [None] * self.num_qubits
        col[q] = {"type": gate_type}
        self.columns.append(col)
        return self

    def h(self, q): return self._add_fixed("H", q)
    def x(self, q): return self._add_fixed("X", q)
    def y(self, q): return self._add_fixed("Y", q)
    def z(self, q): return self._add_fixed("Z", q)
    def s(self, q): return self._add_fixed("S", q)
    def sdg(self, q): return self._add_fixed("SDG", q)
    def t(self, q): return self._add_fixed("T", q)
    def tdg(self, q): return self._add_fixed("TDG", q)

    # ---- parameterized single-qubit gates ----
    def _add_param(self, gate_type, q, theta):
        self._check_qubit(q)
        col = [None] * self.num_qubits
        col[q] = {"type": gate_type, "theta": float(theta)}
        self.columns.append(col)
        return self

    def rx(self, q, theta): return self._add_param("RX", q, theta)
    def ry(self, q, theta): return self._add_param("RY", q, theta)
    def rz(self, q, theta): return self._add_param("RZ", q, theta)

    # ---- two-qubit gates ----
    def _add_two_qubit(self, kind, ctrl, target):
        self._check_qubit(ctrl)
        self._check_qubit(target)
        if ctrl == target:
            raise ValueError(f"control and target must differ (both q[{ctrl}])")
        col = [None] * self.num_qubits
        col[ctrl] = {"type": "ctrl", "pairRow": target, "kind": kind}
        col[target] = {"type": "target", "pairRow": ctrl}
        self.columns.append(col)
        return self

    def cnot(self, ctrl, target): return self._add_two_qubit("cnot", ctrl, target)
    def cz(self, ctrl, target): return self._add_two_qubit("cz", ctrl, target)

    def _check_qubit(self, q):
        if not (0 <= q < self.num_qubits):
            raise ValueError(f"qubit index {q} out of range for a {self.num_qubits}-qubit circuit")

    # ---- interop with the .anyon language ----
    @classmethod
    def from_file(cls, path):
        with open(path) as f:
            source = f.read()
        return cls.from_source(source)

    @classmethod
    def from_source(cls, source):
        program = parse_source(source)
        flat = expand_program(program)
        columns, n = compile_program(flat)
        circuit = cls(n)
        circuit.columns = columns
        return circuit

    def to_anyon_source(self):
        """Export this circuit back to .anyon text — round-trips through
        the same grammar the parser accepts."""
        lines = [f"qubits {self.num_qubits}"]
        for col in self.columns:
            for q, cell in enumerate(col):
                if cell is None or cell.get("type") == "target":
                    continue
                if cell["type"] == "ctrl":
                    kind = "CZ" if cell.get("kind") == "cz" else "CNOT"
                    lines.append(f"{kind} q[{q}], q[{cell['pairRow']}]")
                elif "theta" in cell:
                    lines.append(f"{cell['type']}({cell['theta']}) q[{q}]")
                else:
                    lines.append(f"{cell['type']} q[{q}]")
        return "\n".join(lines) + "\n"

    # ---- execution, via the already-verified engine ----
    def run(self, shots=None):
        result = simulate(self.columns, self.num_qubits)
        output = {
            "probabilities": result["probabilities"],
            "phases": result["phases"],
            "ms": result["ms"],
            "numStates": result["numStates"],
            "backend": result["backend"],
        }
        if shots:
            output["counts"] = sample(result["probabilities"], shots)
        return output

    def __repr__(self):
        return f"Circuit(num_qubits={self.num_qubits}, columns={len(self.columns)})"
