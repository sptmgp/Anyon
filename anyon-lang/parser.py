"""
Anyon Circuit Language (ACL) — parser.

Recursive-descent parser matching the grammar documented in lexer.py.
Produces a small AST: Program(qubit_count, statements), where each
statement is a GateStmt(name, params, qubit_indices, line).
"""
from lexer import tokenize, LexError


class ParseError(Exception):
    def __init__(self, message, line, col):
        super().__init__(f"Parse error at line {line}, col {col}: {message}")
        self.line = line
        self.col = col


class GateStmt:
    def __init__(self, name, params, qubit_indices, line):
        self.name = name          # e.g. "H", "CNOT", "RX"
        self.params = params      # list of floats, e.g. [1.5708] for RX, [] otherwise
        self.qubit_indices = qubit_indices  # e.g. [0] or [0, 1]
        self.line = line

    def __repr__(self):
        return f"GateStmt({self.name}, params={self.params}, qubits={self.qubit_indices})"


class Program:
    def __init__(self, num_qubits, statements):
        self.num_qubits = num_qubits
        self.statements = statements


class Parser:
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
            raise ParseError(f"expected {kind}, got {tok.kind} ({tok.value!r})", tok.line, tok.col)
        return self._advance()

    def _skip_newlines(self):
        while self._peek().kind == "NEWLINE":
            self._advance()

    def parse(self):
        self._skip_newlines()
        num_qubits = self._parse_qubit_decl()
        statements = []
        self._skip_newlines()
        while self._peek().kind != "EOF":
            statements.append(self._parse_gate_stmt())
            self._skip_newlines()
        return Program(num_qubits, statements)

    def _parse_qubit_decl(self):
        tok = self._peek()
        if tok.kind != "IDENT" or tok.value != "qubits":
            raise ParseError("expected 'qubits <N>' declaration at start of program",
                              tok.line, tok.col)
        self._advance()
        n_tok = self._expect("NUMBER")
        if "." in n_tok.value:
            raise ParseError("qubit count must be an integer", n_tok.line, n_tok.col)
        return int(n_tok.value)

    def _parse_qubit_ref(self):
        tok = self._expect("IDENT")
        if tok.value != "q":
            raise ParseError(f"expected qubit reference 'q[N]', got {tok.value!r}", tok.line, tok.col)
        self._expect("LBRACKET")
        idx_tok = self._expect("NUMBER")
        if "." in idx_tok.value:
            raise ParseError("qubit index must be an integer", idx_tok.line, idx_tok.col)
        self._expect("RBRACKET")
        return int(idx_tok.value)

    def _parse_gate_stmt(self):
        name_tok = self._expect("IDENT")
        line = name_tok.line
        params = []
        if self._peek().kind == "LPAREN":
            self._advance()
            num_tok = self._expect("NUMBER")
            params.append(float(num_tok.value))
            self._expect("RPAREN")

        qubit_indices = [self._parse_qubit_ref()]
        while self._peek().kind == "COMMA":
            self._advance()
            qubit_indices.append(self._parse_qubit_ref())

        return GateStmt(name_tok.value.upper(), params, qubit_indices, line)


def parse_source(source):
    tokens = tokenize(source)
    return Parser(tokens).parse()
