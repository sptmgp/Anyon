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


if __name__ == "__main__":
    test_bell_pair_via_language()
    test_ghz_via_language()
    test_language_and_sdk_produce_identical_circuits()
    test_sdk_round_trip_through_anyon_source()
    test_error_handling_reports_correct_line_numbers()
    test_two_qubit_gate_rejects_self_loop()
    print("\nALL ANYON-LANG TESTS PASSED")
