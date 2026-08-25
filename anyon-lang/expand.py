"""
Anyon Circuit Language (ACL) — macro expansion.

Turns the "rich" AST (GateDef, RepeatStmt, symbolic QArg/PArg references)
into a flat list of concrete gate statements — everything resolved to
literal qubit indices and literal float parameters, with `repeat` loops
unrolled and subroutine calls inlined. The output (FlatProgram) has the
exact same shape (.num_qubits, .statements[i].name/.params/.qubit_indices/
.line) that compiler.py has always expected, so compiler.py — already
tested and verified — requires zero changes to support this feature.

Subroutine calls can nest (a gate_def body can call another gate_def), so
expansion is a recursive walk. A depth guard protects against runaway
recursion from mutually-recursive definitions with no base case, which
nothing else in the grammar prevents.
"""
from parser import GateStmt, RepeatStmt, GateDef
from compiler import CompileError, FIXED_GATES, PARAM_GATES, TWO_QUBIT_GATES

BUILTIN_NAMES = FIXED_GATES | PARAM_GATES | TWO_QUBIT_GATES
# Set comfortably below Python's own default recursion limit (~1000) so
# this custom, informative error fires first rather than a generic
# "maximum recursion depth exceeded" from the interpreter itself.
MAX_EXPANSION_DEPTH = 200


class FlatGateStmt:
    """Matches the attribute shape compiler.py's _validate_and_place
    expects: name, params (list[float]), qubit_indices (list[int]), line."""
    def __init__(self, name, params, qubit_indices, line):
        self.name = name
        self.params = params
        self.qubit_indices = qubit_indices
        self.line = line


class FlatProgram:
    def __init__(self, num_qubits, statements):
        self.num_qubits = num_qubits
        self.statements = statements


def _resolve_qarg(qarg, env, line):
    if qarg.index is not None:
        return qarg.index
    if qarg.name not in env["qubits"]:
        raise CompileError(f"internal error: unresolved qubit symbol {qarg.name!r}", line)
    return env["qubits"][qarg.name]


def _resolve_parg(parg, env, line):
    if parg.value is not None:
        return parg.value
    if parg.name not in env["params"]:
        raise CompileError(f"internal error: unresolved parameter symbol {parg.name!r}", line)
    return env["params"][parg.name]


def _expand_statements(statements, env, gate_defs, out, depth):
    if depth > MAX_EXPANSION_DEPTH:
        raise CompileError(
            "expansion depth exceeded — likely a mutually-recursive gate "
            "definition with no base case (repeat/def bodies expand at "
            "compile time, not runtime, so recursion must terminate)"
        )
    for stmt in statements:
        if isinstance(stmt, RepeatStmt):
            for _ in range(stmt.count):
                _expand_statements(stmt.body, env, gate_defs, out, depth + 1)

        elif isinstance(stmt, GateStmt):
            resolved_qubits = [_resolve_qarg(q, env, stmt.line) for q in stmt.qubit_args]
            resolved_params = [_resolve_parg(p, env, stmt.line) for p in stmt.params]

            if stmt.name in gate_defs:
                gd = gate_defs[stmt.name]
                if len(resolved_qubits) != len(gd.qubit_param_names):
                    raise CompileError(
                        f"'{stmt.name}' expects {len(gd.qubit_param_names)} qubit argument(s), "
                        f"got {len(resolved_qubits)}", stmt.line
                    )
                if len(resolved_params) != len(gd.param_names):
                    raise CompileError(
                        f"'{stmt.name}' expects {len(gd.param_names)} numeric parameter(s), "
                        f"got {len(resolved_params)}", stmt.line
                    )
                new_env = {
                    "qubits": dict(zip(gd.qubit_param_names, resolved_qubits)),
                    "params": dict(zip(gd.param_names, resolved_params)),
                }
                _expand_statements(gd.body, new_env, gate_defs, out, depth + 1)
            else:
                # Not a known subroutine — could be a built-in gate, or a
                # genuinely unknown name. Either way, hand it to compiler.py
                # as a flat statement: it already has the exact "unknown
                # gate" error path tested, no need to duplicate that check.
                out.append(FlatGateStmt(stmt.name, resolved_params, resolved_qubits, stmt.line))
        else:
            raise CompileError(f"unexpected statement type during expansion: {type(stmt)}", None)


def expand_program(program):
    gate_defs = {}
    top_level = []
    for stmt in program.statements:
        if isinstance(stmt, GateDef):
            if stmt.name in gate_defs:
                raise CompileError(f"gate '{stmt.name}' is defined more than once", stmt.line)
            if stmt.name in BUILTIN_NAMES:
                raise CompileError(
                    f"gate definition '{stmt.name}' conflicts with a built-in gate name "
                    f"({sorted(BUILTIN_NAMES)})", stmt.line
                )
            gate_defs[stmt.name] = stmt
        else:
            top_level.append(stmt)

    out = []
    _expand_statements(top_level, env={"qubits": {}, "params": {}}, gate_defs=gate_defs, out=out, depth=0)
    return FlatProgram(program.num_qubits, out)
