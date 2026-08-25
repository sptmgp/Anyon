"""
Anyon Circuit Language — test suite.

The most important test here isn't "does it run" — it's
test_language_and_sdk_produce_identical_circuits, which checks that
building the same circuit via .anyon source and via Python method calls
produces byte-identical compiled JSON and identical simulation results.
If the language and the SDK ever silently diverge, this is what catches it.
"""
import numpy as np

from sdk import Circuit
from parser import parse_source, ParseError
from compiler import compile_program, CompileError
from lexer import tokenize, LexError


def test_bell_pair_via_language():
    circuit = Circuit.from_file("examples/bell.anyon")
    result = circuit.run()
    probs = result["probabilities"]
    assert abs(probs[0] - 0.5) < 1e-9, probs
    assert abs(probs[3] - 0.5) < 1e-9, probs
    assert abs(probs[1]) < 1e-9 and abs(probs[2]) < 1e-9, probs
    print("PASS: bell.anyon produces the correct Bell state")


def test_ghz_via_language():
    circuit = Circuit.from_file("examples/ghz.anyon")
    result = circuit.run()
    probs = result["probabilities"]
    assert abs(probs[0] - 0.5) < 1e-9, probs
    assert abs(probs[7] - 0.5) < 1e-9, probs
    print("PASS: ghz.anyon produces the correct GHZ state")


def test_language_and_sdk_produce_identical_circuits():
    """The core cross-check: same circuit, two authoring paths, must agree."""
    source = "qubits 2\nH q[0]\nCNOT q[0], q[1]\n"
    from_lang = Circuit.from_source(source)

    from_sdk = Circuit(2)
    from_sdk.h(0)
    from_sdk.cnot(0, 1)

    assert from_lang.columns == from_sdk.columns, (
        f"Compiled circuits differ:\nlanguage: {from_lang.columns}\nsdk: {from_sdk.columns}"
    )

    result_lang = from_lang.run()
    result_sdk = from_sdk.run()
    assert np.allclose(result_lang["probabilities"], result_sdk["probabilities"]), (
        "Language-compiled and SDK-built circuits gave different simulation results"
    )
    print("PASS: language and SDK produce byte-identical circuits and identical results")


def test_sdk_round_trip_through_anyon_source():
    """Build via SDK -> export to .anyon text -> reparse -> must match."""
    original = Circuit(3)
    original.h(0)
    original.ry(1, 0.7853981633974483)  # pi/4
    original.cnot(0, 2)

    exported_source = original.to_anyon_source()
    reparsed = Circuit.from_source(exported_source)

    assert original.columns == reparsed.columns, (
        f"Round-trip mismatch:\noriginal: {original.columns}\nreparsed: {reparsed.columns}\n"
        f"exported source:\n{exported_source}"
    )
    print("PASS: SDK -> .anyon source -> reparse round-trips exactly")


def test_error_handling_reports_correct_line_numbers():
    """A language people can actually debug needs real error locations, not
    just 'something went wrong'."""
    bad_source = "qubits 2\nH q[0]\nBOGUS_GATE q[0]\n"
    try:
        Circuit.from_source(bad_source)
        assert False, "expected a CompileError for an unknown gate"
    except CompileError as e:
        assert e.line == 3, f"expected error on line 3, got line {e.line}"
        assert "BOGUS_GATE" in str(e)
        print(f"PASS: unknown-gate error correctly reports line 3: {e}")

    out_of_range_source = "qubits 2\nH q[5]\n"
    try:
        Circuit.from_source(out_of_range_source)
        assert False, "expected a CompileError for an out-of-range qubit"
    except CompileError as e:
        assert "out of range" in str(e)
        print(f"PASS: out-of-range qubit correctly rejected: {e}")

    malformed_source = "qubits 2\nH q[0\n"  # missing closing bracket
    try:
        Circuit.from_source(malformed_source)
        assert False, "expected a ParseError for malformed syntax"
    except ParseError as e:
        print(f"PASS: malformed syntax correctly rejected: {e}")


def test_two_qubit_gate_rejects_self_loop():
    try:
        Circuit(2).cnot(0, 0)
        assert False, "expected ValueError for CNOT(q0, q0)"
    except ValueError as e:
        print(f"PASS: CNOT with identical control/target rejected: {e}")


# ---- loops and subroutines ----

def test_repeat_loop_is_identity_for_double_hadamard():
    source = "qubits 1\nrepeat 2 {\n    H q[0]\n}\n"
    circuit = Circuit.from_source(source)
    result = circuit.run()
    assert len(circuit.columns) == 2, f"expected 2 expanded columns, got {len(circuit.columns)}"
    assert abs(result["probabilities"][0] - 1.0) < 1e-9, result["probabilities"]
    print("PASS: repeat-2 H is identity (matches H*H = I)")


def test_subroutine_produces_two_independent_bell_pairs():
    source = (
        "def bell_pair(qa, qb) {\n"
        "    H qa\n"
        "    CNOT qa, qb\n"
        "}\n\n"
        "qubits 4\n"
        "bell_pair q[0], q[1]\n"
        "bell_pair q[2], q[3]\n"
    )
    circuit = Circuit.from_source(source)
    result = circuit.run()
    probs = result["probabilities"]
    expected_nonzero = {
        int("0000", 2): 0.25,
        int("0011", 2): 0.25,
        int("1100", 2): 0.25,
        int("1111", 2): 0.25,
    }
    for idx, expected_p in expected_nonzero.items():
        assert abs(probs[idx] - expected_p) < 1e-9, f"index {idx}: expected {expected_p}, got {probs[idx]}"
    for idx, p in enumerate(probs):
        if idx not in expected_nonzero:
            assert p < 1e-9, f"unexpected nonzero probability at index {idx}: {p}"
    print("PASS: subroutine call produces two independent Bell pairs (4 equal 0.25 peaks)")


def test_subroutine_numeric_parameter_matches_direct_sdk_call():
    theta = 1.5707963267948966
    source = f"def rotate(theta)(qa) {{\n    RY(theta) qa\n}}\n\nqubits 1\nrotate({theta}) q[0]\n"
    via_subroutine = Circuit.from_source(source).run()

    direct = Circuit(1)
    direct.ry(0, theta)
    via_direct_call = direct.run()

    assert np.allclose(via_subroutine["probabilities"], via_direct_call["probabilities"]), (
        "Subroutine-parameterized RY gave a different result than calling .ry() directly"
    )
    print("PASS: numeric parameter substitution through a subroutine matches the direct SDK call")


def test_nested_subroutine_calls():
    source = (
        "def bell_pair(qa, qb) {\n    H qa\n    CNOT qa, qb\n}\n"
        "def ghz3(qa, qb, qc) {\n    bell_pair qa, qb\n    CNOT qb, qc\n}\n\n"
        "qubits 3\nghz3 q[0], q[1], q[2]\n"
    )
    circuit = Circuit.from_source(source)
    result = circuit.run()
    probs = result["probabilities"]
    assert abs(probs[0] - 0.5) < 1e-9 and abs(probs[7] - 0.5) < 1e-9, probs
    print("PASS: nested subroutine calls (def calling def) produce the correct GHZ state")


def test_mutual_recursion_raises_clear_error_not_a_crash():
    source = "def a(qa) {\n    b qa\n}\ndef b(qa) {\n    a qa\n}\n\nqubits 1\na q[0]\n"
    try:
        Circuit.from_source(source)
        assert False, "expected CompileError for unbounded mutual recursion"
    except CompileError as e:
        assert "expansion depth exceeded" in str(e)
        print(f"PASS: mutually-recursive definitions with no base case raise a clear error: {e}")


def test_undefined_qubit_symbol_rejected_at_parse_time():
    source = "def f(qa) {\n    H qb\n}\n\nqubits 1\nf q[0]\n"
    try:
        Circuit.from_source(source)
        assert False, "expected ParseError for undefined symbol 'qb'"
    except ParseError as e:
        assert "qb" in str(e)
        print(f"PASS: undefined qubit symbol inside a def body rejected at parse time: {e}")


def test_wrong_arity_call_rejected():
    source = "def bell_pair(qa, qb) {\n    H qa\n    CNOT qa, qb\n}\n\nqubits 3\nbell_pair q[0], q[1], q[2]\n"
    try:
        Circuit.from_source(source)
        assert False, "expected CompileError for calling bell_pair with 3 qubit args instead of 2"
    except CompileError as e:
        assert "expects 2 qubit argument" in str(e)
        print(f"PASS: wrong-arity subroutine call rejected: {e}")


if __name__ == "__main__":
    test_bell_pair_via_language()
    test_ghz_via_language()
    test_language_and_sdk_produce_identical_circuits()
    test_sdk_round_trip_through_anyon_source()
    test_error_handling_reports_correct_line_numbers()
    test_two_qubit_gate_rejects_self_loop()
    test_repeat_loop_is_identity_for_double_hadamard()
    test_subroutine_produces_two_independent_bell_pairs()
    test_subroutine_numeric_parameter_matches_direct_sdk_call()
    test_nested_subroutine_calls()
    test_mutual_recursion_raises_clear_error_not_a_crash()
    test_undefined_qubit_symbol_rejected_at_parse_time()
    test_wrong_arity_call_rejected()
    print("\nALL ANYON-LANG TESTS PASSED")
