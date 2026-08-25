"""
Tests for the dynamic-circuit .anyon dialect (dynamic_lang.py) — checks
that compiling the *text* form produces correct results, cross-checked
against the hand-built Python instruction list already verified in
test_dynamic.py.
"""
import numpy as np

from dynamic_lang import compile_dynamic_source, DynamicParseError
from compiler import CompileError
from dynamic_engine import run_shots
from lexer import LexError


def test_teleportation_from_anyon_source_matches_theory():
    with open("examples/teleportation.anyon") as f:
        source = f.read()
    n_qubits, n_clbits, instructions = compile_dynamic_source(source)
    assert n_qubits == 3 and n_clbits == 3

    theta = 1.0471975511965976  # matches the file: pi/3
    shots = 4000
    counts = run_shots(instructions, n_qubits, n_clbits, shots=shots, seed=42)
    measured_p1 = sum(c for (c0, c1, c2), c in counts.items() if c2 == 1) / shots
    expected_p1 = np.sin(theta / 2) ** 2
    assert abs(measured_p1 - expected_p1) < 0.03, (
        f"expected {expected_p1:.4f}, got {measured_p1:.4f}"
    )
    print(f"PASS: teleportation.anyon compiles and runs correctly "
          f"(measured P(1)={measured_p1:.4f}, expected {expected_p1:.4f})")


def test_text_source_matches_hand_built_instructions():
    """The .anyon compiler and a hand-built Python instruction list for the
    identical circuit must agree — same cross-check discipline as the
    static language's SDK-vs-text agreement test."""
    source = (
        "qubits 2\nclbits 2\n"
        "H q[0]\n"
        "measure q[0] -> c[0]\n"
        "if c[0] == 1 {\n    X q[1]\n}\n"
        "measure q[1] -> c[1]\n"
    )
    n_qubits, n_clbits, instructions = compile_dynamic_source(source)

    hand_built = [
        {"op": "gate", "type": "H", "qubits": [0]},
        {"op": "measure", "qubit": 0, "clbit": 0},
        {"op": "if", "clbit": 0, "value": 1, "body": [{"op": "gate", "type": "X", "qubits": [1]}]},
        {"op": "measure", "qubit": 1, "clbit": 1},
    ]
    assert instructions == hand_built, f"compiled instructions differ:\n{instructions}\nvs\n{hand_built}"

    counts_a = run_shots(instructions, n_qubits, n_clbits, shots=2000, seed=5)
    counts_b = run_shots(hand_built, 2, 2, shots=2000, seed=5)
    assert counts_a == counts_b, "identical instructions with identical seed produced different results"
    print("PASS: .anyon-compiled instructions are byte-identical to the hand-built Python list, "
          "and produce identical results with the same seed")


def test_undeclared_clbit_range_rejected():
    source = "qubits 1\nclbits 1\nmeasure q[0] -> c[5]\n"
    try:
        compile_dynamic_source(source)
        assert False, "expected CompileError for out-of-range clbit"
    except CompileError as e:
        assert "clbit index 5" in str(e)
        print(f"PASS: out-of-range clbit rejected: {e}")


def test_malformed_if_syntax_rejected():
    source = "qubits 1\nclbits 1\nif c[0] = 1 {\n    X q[0]\n}\n"  # single '=' instead of '=='
    try:
        compile_dynamic_source(source)
        assert False, "expected an error for malformed 'if' condition"
    except (DynamicParseError, LexError) as e:
        # A bare '=' isn't a valid token at all, so the lexer correctly
        # rejects it before the parser even runs — either error type here
        # is a correct rejection of invalid syntax.
        print(f"PASS: malformed if-condition syntax rejected: {e}")


if __name__ == "__main__":
    test_teleportation_from_anyon_source_matches_theory()
    test_text_source_matches_hand_built_instructions()
    test_undeclared_clbit_range_rejected()
    test_malformed_if_syntax_rejected()
    print("\nALL DYNAMIC-LANGUAGE TESTS PASSED")
