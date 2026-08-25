"""
Anyon Circuit Language (ACL) — lexer.

Grammar (informal EBNF), documented here since it's the source of truth
for both the lexer and parser:

    program      := statement*
    statement    := qubit_decl | gate_def | repeat_stmt | gate_stmt
    qubit_decl   := "qubits" INTEGER
    gate_def     := "def" IDENT "(" ident_list ")" ( "(" ident_list ")" )? "{" statement* "}"
                     -- one paren group -> all qubit parameter names
                     -- two paren groups -> (numeric parameter names)(qubit parameter names)
    repeat_stmt  := "repeat" INTEGER "{" statement* "}"
    gate_stmt    := IDENT ("(" arg_list? ")")? qubit_arg ("," qubit_arg)*
                     -- IDENT is either a built-in gate (H, CNOT, RX, ...)
                     -- or a name previously introduced by a gate_def
    qubit_arg    := "q" "[" INTEGER "]"   -- concrete qubit reference
                   | IDENT                 -- symbolic, only valid inside a
                                            -- gate_def body, referring to
                                            -- one of its qubit parameters
    arg_list     := arg ("," arg)*
    arg          := NUMBER | IDENT          -- IDENT only valid inside a
                                             -- gate_def body (numeric param)
    comment      := "//" ... end of line  |  "#" ... end of line

Example — a reusable subroutine and a loop:

    def bell_pair(qa, qb) {
        H qa
        CNOT qa, qb
    }

    qubits 4
    bell_pair(q[0], q[1])
    bell_pair(q[2], q[3])
    repeat 2 {
        H q[0]
    }

`repeat` and `def` calls are expanded into a flat gate list *before*
compilation (see expand.py) — the compiler itself only ever sees plain,
fully-resolved gates, unchanged from before this feature existed.

Each expanded statement occupies its own "column" (moment) when compiled —
gates on different lines never run in parallel even if they touch disjoint
qubits. This mirrors Cirq's "Moment" model and keeps the compiler simple and
unambiguous; explicit parallel scheduling could be added later but isn't
needed for correctness.
"""

TOKEN_SPEC = [
    ("ARROW", r"->"),
    ("EQEQ", r"=="),
    ("NUMBER", r"\d+\.\d+|\d+"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("LBRACKET", r"\["),
    ("RBRACKET", r"\]"),
    ("LBRACE", r"\{"),
    ("RBRACE", r"\}"),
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
