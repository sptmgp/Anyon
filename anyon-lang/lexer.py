"""
Anyon Circuit Language (ACL) — lexer.

Grammar (informal EBNF), documented here since it's the source of truth
for both the lexer and parser:

    program      := statement*
    statement    := qubit_decl | gate_stmt
    qubit_decl   := "qubits" INTEGER
    gate_stmt    := IDENT ("(" NUMBER ")")? qubit_ref ("," qubit_ref)*
    qubit_ref    := "q" "[" INTEGER "]"
    comment      := "//" ... end of line  |  "#" ... end of line

Example:

    qubits 2
    H q[0]
    CNOT q[0], q[1]

Each statement occupies its own "column" (moment) when compiled — gates on
different lines never run in parallel even if they touch disjoint qubits.
This mirrors Cirq's "Moment" model and keeps the compiler simple and
unambiguous; explicit parallel scheduling could be added later but isn't
needed for correctness.
"""

TOKEN_SPEC = [
    ("NUMBER", r"\d+\.\d+|\d+"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("LBRACKET", r"\["),
    ("RBRACKET", r"\]"),
    ("COMMA", r","),
    ("COMMENT", r"//[^\n]*|#[^\n]*"),
    ("NEWLINE", r"\n"),
    ("WS", r"[ \t]+"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
]

import re

_MASTER_RE = re.compile("|".join(f"(?P<{name}>{pattern})" for name, pattern in TOKEN_SPEC))


class Token:
    __slots__ = ("kind", "value", "line", "col")

    def __init__(self, kind, value, line, col):
        self.kind = kind
        self.value = value
        self.line = line
        self.col = col

    def __repr__(self):
        return f"Token({self.kind}, {self.value!r}, line={self.line}, col={self.col})"


class LexError(Exception):
    def __init__(self, message, line, col):
        super().__init__(f"Lex error at line {line}, col {col}: {message}")
        self.line = line
        self.col = col


def tokenize(source):
    """Returns a list of Tokens (NEWLINE, WS, COMMENT are dropped except
    NEWLINE, which the parser uses as a statement terminator)."""
    tokens = []
    line = 1
    line_start = 0
    pos = 0
    length = len(source)

    while pos < length:
        match = _MASTER_RE.match(source, pos)
        if match is None:
            col = pos - line_start + 1
            raise LexError(f"unexpected character {source[pos]!r}", line, col)
        kind = match.lastgroup
        value = match.group()
        col = match.start() - line_start + 1

        if kind == "NEWLINE":
            tokens.append(Token("NEWLINE", value, line, col))
            line += 1
            line_start = match.end()
        elif kind in ("WS", "COMMENT"):
            pass  # skip
        else:
            tokens.append(Token(kind, value, line, col))

        pos = match.end()

    tokens.append(Token("EOF", "", line, pos - line_start + 1))
    return tokens
