"""
Anyon Circuit Language — dynamic circuit dialect.

Extends the language with mid-circuit measurement and classical control
flow:

    qubits 3
    clbits 3

    RY(1.0471975511965976) q[0]
    H q[1]
    CNOT q[1], q[2]
    CNOT q[0], q[1]
    H q[0]
    measure q[0] -> c[0]
    measure q[1] -> c[1]
    if c[1] == 1 {
        X q[2]
    }
    if c[0] == 1 {
        Z q[2]
    }
    measure q[2] -> c[2]

This is a deliberately separate parser/compiler from parser.py/compiler.py,
not an extension bolted onto them. Static circuits (no measure/if) compile
to a fixed column list and run deterministically; dynamic circuits compile
to an instruction list and run as stochastic trajectories (see
dynamic_engine.py) — different enough execution models that keeping them
as separate code paths avoids putting branching logic anywhere near the
already-verified static compiler.

Does not currently support repeat/def inside dynamic programs — see
DYNAMIC.md for why that's a real, stated limitation rather than an
oversight.
"""
from lexer import tokenize
from compiler import FIXED_GATES, PARAM_GATES, TWO_QUBIT_GATES, CompileError


class DynamicParseError(Exception):
    def __init__(self, message, line, col):
        super().__init__(f"Parse error at line {line}, col {col}: {message}")
        self.line = line
        self.col = col


class DynamicParser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def _peek(self):
        return self.tokens[self.pos]

    def _advance(self):
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _expect(self, kind):
        tok = self._peek()
        if tok.kind != kind:
            raise DynamicParseError(f"expected {kind}, got {tok.kind} ({tok.value!r})", tok.line, tok.col)
        return self._advance()

    def _skip_newlines(self):
        while self._peek().kind == "NEWLINE":
            self._advance()

    def parse(self):
        self._skip_newlines()
        num_qubits = self._parse_decl("qubits")
        self._skip_newlines()
        num_clbits = self._parse_decl("clbits")
        self._skip_newlines()
        instructions = self._parse_block("EOF")
        return num_qubits, num_clbits, instructions

    def _parse_decl(self, keyword):
        tok = self._peek()
        if tok.kind != "IDENT" or tok.value != keyword:
            raise DynamicParseError(f"expected '{keyword} <N>' declaration", tok.line, tok.col)
        self._advance()
        n_tok = self._expect("NUMBER")
        if "." in n_tok.value:
            raise DynamicParseError(f"{keyword} count must be an integer", n_tok.line, n_tok.col)
        return int(n_tok.value)

    def _parse_block(self, terminator):
        instructions = []
        self._skip_newlines()
        while self._peek().kind != terminator:
            if self._peek().kind == "EOF":
                raise DynamicParseError(f"unexpected end of file, expected {terminator}",
                                         self._peek().line, self._peek().col)
            instructions.append(self._parse_statement())
            self._skip_newlines()
        return instructions

    def _parse_qubit_ref(self):
        tok = self._expect("IDENT")
        if tok.value != "q":
            raise DynamicParseError(f"expected qubit reference q[N], got {tok.value!r}", tok.line, tok.col)
        self._expect("LBRACKET")
        idx_tok = self._expect("NUMBER")
        self._expect("RBRACKET")
        return int(idx_tok.value)

    def _parse_clbit_ref(self):
        tok = self._expect("IDENT")
        if tok.value != "c":
            raise DynamicParseError(f"expected classical bit reference c[N], got {tok.value!r}", tok.line, tok.col)
        self._expect("LBRACKET")
        idx_tok = self._expect("NUMBER")
        self._expect("RBRACKET")
        return int(idx_tok.value)

    def _parse_statement(self):
        tok = self._peek()
        if tok.kind == "IDENT" and tok.value == "measure":
            return self._parse_measure()
        if tok.kind == "IDENT" and tok.value == "if":
            return self._parse_if()
        return self._parse_gate()

    def _parse_measure(self):
        self._advance()  # "measure"
        qubit = self._parse_qubit_ref()
        self._expect("ARROW")
        clbit = self._parse_clbit_ref()
        return {"op": "measure", "qubit": qubit, "clbit": clbit}

    def _parse_if(self):
        if_tok = self._advance()  # "if"
        clbit = self._parse_clbit_ref()
        self._expect("EQEQ")
        val_tok = self._expect("NUMBER")
        value = int(val_tok.value)
        if value not in (0, 1):
            raise DynamicParseError("classical bit comparison value must be 0 or 1",
                                     val_tok.line, val_tok.col)
        self._skip_newlines()
        self._expect("LBRACE")
        body = self._parse_block("RBRACE")
        self._expect("RBRACE")
        return {"op": "if", "clbit": clbit, "value": value, "body": body}

    def _parse_gate(self):
        name_tok = self._expect("IDENT")
        name = name_tok.value.upper()
        params = {}
        if self._peek().kind == "LPAREN":
            self._advance()
            num_tok = self._expect("NUMBER")
            params["theta"] = float(num_tok.value)
            self._expect("RPAREN")

        qubits = [self._parse_qubit_ref()]
        while self._peek().kind == "COMMA":
            self._advance()
            qubits.append(self._parse_qubit_ref())

        _validate_gate(name, params, qubits, name_tok.line)
        instr = {"op": "gate", "type": name, "qubits": qubits}
        instr.update(params)
        return instr


def _validate_gate(name, params, qubits, line):
    if name in FIXED_GATES:
        if len(qubits) != 1:
            raise CompileError(f"{name} expects 1 qubit argument, got {len(qubits)}", line)
        if params:
            raise CompileError(f"{name} takes no parameters", line)
    elif name in PARAM_GATES:
        if len(qubits) != 1:
            raise CompileError(f"{name} expects 1 qubit argument, got {len(qubits)}", line)
        if "theta" not in params:
            raise CompileError(f"{name} requires a parameter, e.g. {name}(1.57) q[0]", line)
    elif name in TWO_QUBIT_GATES:
        if len(qubits) != 2:
            raise CompileError(f"{name} expects 2 qubit arguments, got {len(qubits)}", line)
        if qubits[0] == qubits[1]:
            raise CompileError(f"{name} control and target must differ (both q[{qubits[0]}])", line)
    else:
        raise CompileError(
            f"unknown gate {name!r} (known gates: {sorted(FIXED_GATES | PARAM_GATES | TWO_QUBIT_GATES)})",
            line,
        )


def compile_dynamic_source(source):
    """Returns (num_qubits, num_clbits, instructions) ready for
    dynamic_engine.run_shots()."""
    tokens = tokenize(source)
    parser = DynamicParser(tokens)
    num_qubits, num_clbits, raw_instructions = parser.parse()

    # Rewrite CNOT/CZ's flat qubit list into the [ctrl, target] pairs
    # dynamic_engine.py expects (already the case here — qubits list order
    # IS [ctrl, target] since that's parse order — so no rewrite needed,
    # this is just the validation pass for qubit range).
    def _check_range(instrs):
        for instr in instrs:
            if instr["op"] == "gate":
                for q in instr["qubits"]:
                    if not (0 <= q < num_qubits):
                        raise CompileError(f"qubit index {q} out of range for a {num_qubits}-qubit circuit")
            elif instr["op"] == "measure":
                if not (0 <= instr["qubit"] < num_qubits):
                    raise CompileError(f"qubit index {instr['qubit']} out of range for a {num_qubits}-qubit circuit")
                if not (0 <= instr["clbit"] < num_clbits):
                    raise CompileError(f"clbit index {instr['clbit']} out of range for {num_clbits} classical bits")
            elif instr["op"] == "if":
                if not (0 <= instr["clbit"] < num_clbits):
                    raise CompileError(f"clbit index {instr['clbit']} out of range for {num_clbits} classical bits")
                _check_range(instr["body"])

    _check_range(raw_instructions)
    return num_qubits, num_clbits, raw_instructions
