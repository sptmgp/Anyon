"""
Anyon Circuit Language (ACL) — compiler.

Takes a parsed Program (see parser.py) and produces the exact same
column-based circuit JSON format that backend/src/lib/quantumEngine.js and
gpu-worker/engine.py already consume and have been verified against known
quantum-state identities. This module does not reimplement any simulation
math — it only translates syntax into that existing, tested data
structure, which is the entire point: correctness of the *simulator* was
already established elsewhere, so the compiler only needs to be a faithful
translation.
"""

FIXED_GATES = {"H", "X", "Y", "Z", "S", "SDG", "T", "TDG"}
PARAM_GATES = {"RX", "RY", "RZ"}
TWO_QUBIT_GATES = {"CNOT", "CZ"}


class CompileError(Exception):
    def __init__(self, message, line=None):
        self.line = line
        loc = f" (line {line})" if line is not None else ""
        super().__init__(f"Compile error{loc}: {message}")


def compile_program(program):
    """Returns (circuit_columns, num_qubits)."""
    n = program.num_qubits
    if n < 1:
        raise CompileError(f"qubit count must be >= 1, got {n}")

    columns = []
    for stmt in program.statements:
        col = [None] * n
        _validate_and_place(stmt, col, n)
        columns.append(col)
    return columns, n


def _validate_and_place(stmt, col, n_qubits):
    for q in stmt.qubit_indices:
        if not (0 <= q < n_qubits):
            raise CompileError(
                f"qubit index {q} out of range for a {n_qubits}-qubit circuit", stmt.line
            )

    if stmt.name in FIXED_GATES:
        _require_arity(stmt, 1)
        _require_params(stmt, 0)
        col[stmt.qubit_indices[0]] = {"type": stmt.name}

    elif stmt.name in PARAM_GATES:
        _require_arity(stmt, 1)
        _require_params(stmt, 1)
        col[stmt.qubit_indices[0]] = {"type": stmt.name, "theta": stmt.params[0]}

    elif stmt.name in TWO_QUBIT_GATES:
        _require_arity(stmt, 2)
        _require_params(stmt, 0)
        ctrl, target = stmt.qubit_indices
        if ctrl == target:
            raise CompileError(f"{stmt.name} control and target must differ (both q[{ctrl}])", stmt.line)
        kind = "cz" if stmt.name == "CZ" else "cnot"
        col[ctrl] = {"type": "ctrl", "pairRow": target, "kind": kind}
        col[target] = {"type": "target", "pairRow": ctrl}

    else:
        raise CompileError(
            f"unknown gate {stmt.name!r} (known gates: "
            f"{sorted(FIXED_GATES | PARAM_GATES | TWO_QUBIT_GATES)})",
            stmt.line,
        )


def _require_arity(stmt, n):
    if len(stmt.qubit_indices) != n:
        raise CompileError(
            f"{stmt.name} expects {n} qubit argument(s), got {len(stmt.qubit_indices)}", stmt.line
        )


def _require_params(stmt, n):
    if len(stmt.params) != n:
        raise CompileError(
            f"{stmt.name} expects {n} parameter(s) in parentheses, got {len(stmt.params)}", stmt.line
        )
