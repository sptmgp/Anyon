"""
Anyon Circuit Language (ACL) — parser.

Recursive-descent parser matching the grammar documented in lexer.py.
Produces a "rich" AST (GateDef, RepeatStmt, GateStmt with QArg/PArg
argument wrappers) that expand.py flattens into plain, fully-resolved gate
statements before compilation — compiler.py never sees defs, repeats, or
symbolic references, only concrete gates with literal qubit indices and
numeric parameters, exactly as it did before this feature existed.
"""
from lexer import tokenize


class ParseError(Exception):
    def __init__(self, message, line, col):
        super().__init__(f"Parse error at line {line}, col {col}: {message}")
        self.line = line
        self.col = col


# ---- argument wrappers: either a concrete literal or a symbolic name that
# only resolves inside the body of the gate_def that declared it ----

class QArg:
    """A qubit argument: concrete q[N] or a symbolic parameter name."""
    def __init__(self, index=None, name=None):
        self.index = index  # int, if concrete
        self.name = name    # str, if symbolic
        assert (index is None) != (name is None), "QArg must be exactly one of index/name"

    def __repr__(self):
        return f"q[{self.index}]" if self.index is not None else self.name


class PArg:
    """A numeric parameter argument: a literal float or a symbolic name."""
    def __init__(self, value=None, name=None):
        self.value = value
        self.name = name
        assert (value is None) != (name is None), "PArg must be exactly one of value/name"

    def __repr__(self):
        return str(self.value) if self.value is not None else self.name


class GateStmt:
    """A gate application or a call to a user-defined subroutine — parser
    doesn't distinguish; expand.py resolves which based on the name."""
    def __init__(self, name, params, qubit_args, line):
        self.name = name
        self.params = params        # list[PArg]
        self.qubit_args = qubit_args  # list[QArg]
        self.line = line

    def __repr__(self):
        return f"GateStmt({self.name}, params={self.params}, qubits={self.qubit_args})"


class RepeatStmt:
    def __init__(self, count, body, line):
        self.count = count
        self.body = body  # list of statements
        self.line = line


class GateDef:
    def __init__(self, name, param_names, qubit_param_names, body, line):
        self.name = name
        self.param_names = param_names            # list[str], numeric params
        self.qubit_param_names = qubit_param_names  # list[str], qubit params
        self.body = body                            # list of statements
        self.line = line


class Program:
    def __init__(self, num_qubits, statements):
        self.num_qubits = num_qubits
        self.statements = statements  # top-level list: GateDef | RepeatStmt | GateStmt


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
        # Gate definitions are allowed before the qubits declaration (they
        # don't depend on qubit count) as well as after it — anywhere at
        # the top level.
        statements = []
        while self._peek().kind == "IDENT" and self._peek().value == "def":
            statements.append(self._parse_gate_def())
            self._skip_newlines()
        num_qubits = self._parse_qubit_decl()
        statements.extend(self._parse_statement_list(
            qubit_scope=set(), param_scope=set(), allow_def=True, terminator="EOF"
        ))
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
        self._skip_newlines()
        return int(n_tok.value)

    def _parse_statement_list(self, qubit_scope, param_scope, allow_def, terminator):
        """Parses statements until the given terminator token kind
        ('EOF' or 'RBRACE'). Does not consume the terminator."""
        statements = []
        self._skip_newlines()
        while self._peek().kind != terminator:
            if self._peek().kind == "EOF":
                raise ParseError(f"unexpected end of file, expected {terminator}",
                                  self._peek().line, self._peek().col)
            statements.append(self._parse_statement(qubit_scope, param_scope, allow_def))
            self._skip_newlines()
        return statements

    def _parse_statement(self, qubit_scope, param_scope, allow_def):
        tok = self._peek()
        if tok.kind == "IDENT" and tok.value == "def":
            if not allow_def:
                raise ParseError("gate definitions ('def') can only appear at the top level, "
                                  "not nested inside repeat/def bodies", tok.line, tok.col)
            return self._parse_gate_def()
        if tok.kind == "IDENT" and tok.value == "repeat":
            return self._parse_repeat_stmt(qubit_scope, param_scope)
        return self._parse_gate_stmt(qubit_scope, param_scope)

    def _parse_ident_list(self):
        """Parses a comma-separated list of bare identifiers inside parens
        (used for gate_def's parameter name lists). Assumes the opening
        paren has already been consumed."""
        names = []
        if self._peek().kind != "RPAREN":
            names.append(self._expect("IDENT").value)
            while self._peek().kind == "COMMA":
                self._advance()
                names.append(self._expect("IDENT").value)
        self._expect("RPAREN")
        return names

    def _parse_gate_def(self):
        def_tok = self._advance()  # consume "def"
        name_tok = self._expect("IDENT")
        self._expect("LPAREN")
        first_list = self._parse_ident_list()
        # Two forms: "def f(qa, qb) { ... }" (one group -> all qubit params,
        # zero numeric params) or "def f(theta)(qa) { ... }" (two groups ->
        # numeric params, then qubit params). Disambiguate by whether a
        # second LPAREN follows immediately.
        if self._peek().kind == "LPAREN":
            param_names = first_list
            self._advance()
            qubit_param_names = self._parse_ident_list()
        else:
            param_names = []
            qubit_param_names = first_list

        if len(qubit_param_names) == 0:
            raise ParseError(f"gate definition '{name_tok.value}' must declare at least one qubit parameter",
                              def_tok.line, def_tok.col)
        overlap = set(param_names) & set(qubit_param_names)
        if overlap:
            raise ParseError(f"parameter name(s) {sorted(overlap)} used as both a numeric and "
                              f"qubit parameter in '{name_tok.value}'", def_tok.line, def_tok.col)

        self._skip_newlines()
        self._expect("LBRACE")
        body = self._parse_statement_list(
            qubit_scope=set(qubit_param_names), param_scope=set(param_names),
            allow_def=False, terminator="RBRACE",
        )
        self._expect("RBRACE")
        return GateDef(name_tok.value, param_names, qubit_param_names, body, def_tok.line)

    def _parse_repeat_stmt(self, qubit_scope, param_scope):
        repeat_tok = self._advance()  # consume "repeat"
        count_tok = self._expect("NUMBER")
        if "." in count_tok.value:
            raise ParseError("repeat count must be an integer", count_tok.line, count_tok.col)
        count = int(count_tok.value)
        if count < 0:
            raise ParseError("repeat count must be non-negative", count_tok.line, count_tok.col)

        self._skip_newlines()
        self._expect("LBRACE")
        body = self._parse_statement_list(
            qubit_scope=qubit_scope, param_scope=param_scope, allow_def=False, terminator="RBRACE",
        )
        self._expect("RBRACE")
        return RepeatStmt(count, body, repeat_tok.line)

    def _parse_qubit_arg(self, qubit_scope):
        tok = self._peek()
        if tok.kind != "IDENT":
            raise ParseError(f"expected a qubit reference (q[N] or a parameter name), got {tok.kind}",
                              tok.line, tok.col)
        if tok.value == "q":
            self._advance()
            self._expect("LBRACKET")
            idx_tok = self._expect("NUMBER")
            if "." in idx_tok.value:
                raise ParseError("qubit index must be an integer", idx_tok.line, idx_tok.col)
            self._expect("RBRACKET")
            return QArg(index=int(idx_tok.value))
        # bare identifier: must be a declared qubit parameter in scope
        if tok.value not in qubit_scope:
            in_scope_msg = f" (in scope here: {sorted(qubit_scope)})" if qubit_scope else " (no symbolic qubit parameters are in scope here — did you mean q[N]?)"
            raise ParseError(f"undefined qubit reference {tok.value!r}{in_scope_msg}", tok.line, tok.col)
        self._advance()
        return QArg(name=tok.value)

    def _parse_arg(self, param_scope):
        tok = self._peek()
        if tok.kind == "NUMBER":
            self._advance()
            return PArg(value=float(tok.value))
        if tok.kind == "IDENT":
            if tok.value not in param_scope:
                in_scope_msg = f" (in scope here: {sorted(param_scope)})" if param_scope else " (no symbolic numeric parameters are in scope here)"
                raise ParseError(f"undefined parameter reference {tok.value!r}{in_scope_msg}", tok.line, tok.col)
            self._advance()
            return PArg(name=tok.value)
        raise ParseError(f"expected a number or parameter name, got {tok.kind}", tok.line, tok.col)

    def _parse_gate_stmt(self, qubit_scope, param_scope):
        name_tok = self._expect("IDENT")
        line = name_tok.line
        params = []
        if self._peek().kind == "LPAREN":
            self._advance()
            if self._peek().kind != "RPAREN":
                params.append(self._parse_arg(param_scope))
                while self._peek().kind == "COMMA":
                    self._advance()
                    params.append(self._parse_arg(param_scope))
            self._expect("RPAREN")

        qubit_args = [self._parse_qubit_arg(qubit_scope)]
        while self._peek().kind == "COMMA":
            self._advance()
            qubit_args.append(self._parse_qubit_arg(qubit_scope))

        return GateStmt(name_tok.value, params, qubit_args, line)


def parse_source(source):
    tokens = tokenize(source)
    return Parser(tokens).parse()
