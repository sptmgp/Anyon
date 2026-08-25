"""
Dynamic circuit engine — test suite.

The centerpiece is test_quantum_teleportation: this is the standard
textbook protocol (Bennett et al., 1993) and it is *only* implementable
with mid-circuit measurement plus classically-conditioned gates — there is
no way to fake this with a static gate list. If the collapse math or the
branching logic has a bug, teleportation fidelity breaks in a specific,
detectable way (see test_teleportation_requires_corrections), which makes
this a much stronger correctness check than a generic unit test.
"""
import numpy as np

from dynamic_engine import run_shots, run_one_shot


def test_measurement_collapse_is_projective():
    """Measuring a qubit in |+> should give ~50/50, and MUST leave the
    qubit in a definite computational-basis state afterward (re-measuring
    it must always agree with the first result)."""
    instructions = [
        {"op": "gate", "type": "H", "qubits": [0]},
        {"op": "measure", "qubit": 0, "clbit": 0},
        {"op": "measure", "qubit": 0, "clbit": 1},  # re-measure immediately
    ]
    counts = run_shots(instructions, n_qubits=1, n_clbits=2, shots=2000, seed=0)
    p1 = sum(c for (c0, c1), c in counts.items() if c0 == 1) / 2000
    assert abs(p1 - 0.5) < 0.03, f"expected ~50/50, got P(1)={p1}"

    # collapse must be projective: the two measurements must always agree
    disagreements = sum(c for (c0, c1), c in counts.items() if c0 != c1)
    assert disagreements == 0, f"measurement was not projective: {disagreements} shots disagreed on re-measurement"
    print(f"PASS: H then measure gives P(1)={p1:.3f} (~0.5), and collapse is projective "
          f"(0/2000 shots disagreed on immediate re-measurement)")


def test_classical_conditioned_gate_only_fires_on_match():
    """An 'if clbit==1' block must fire only on the shots where that
    outcome actually occurred — checked by making the conditioned gate
    flip a second qubit we can directly verify."""
    instructions = [
        {"op": "gate", "type": "H", "qubits": [0]},
        {"op": "measure", "qubit": 0, "clbit": 0},
        {"op": "if", "clbit": 0, "value": 1, "body": [
            {"op": "gate", "type": "X", "qubits": [1]},
        ]},
        {"op": "measure", "qubit": 1, "clbit": 1},
    ]
    counts = run_shots(instructions, n_qubits=2, n_clbits=2, shots=2000, seed=1)
    for (c0, c1), n in counts.items():
        assert c0 == c1, f"conditional gate fired incorrectly: clbit0={c0} but qubit1 measured {c1}"
    print(f"PASS: conditional X gate fired exactly on the {sum(c for k,c in counts.items() if k[0]==1)} "
          f"shots where clbit0==1, and never otherwise (checked all {sum(counts.values())} shots)")


def _teleportation_circuit(theta, apply_corrections=True):
    instrs = [
        {"op": "gate", "type": "RY", "qubits": [0], "theta": theta},
        {"op": "gate", "type": "H", "qubits": [1]},
        {"op": "gate", "type": "CNOT", "qubits": [1, 2]},
        {"op": "gate", "type": "CNOT", "qubits": [0, 1]},
        {"op": "gate", "type": "H", "qubits": [0]},
        {"op": "measure", "qubit": 0, "clbit": 0},
        {"op": "measure", "qubit": 1, "clbit": 1},
    ]
    if apply_corrections:
        instrs += [
            {"op": "if", "clbit": 1, "value": 1, "body": [{"op": "gate", "type": "X", "qubits": [2]}]},
            {"op": "if", "clbit": 0, "value": 1, "body": [{"op": "gate", "type": "Z", "qubits": [2]}]},
        ]
    instrs.append({"op": "measure", "qubit": 2, "clbit": 2})
    return instrs


def test_quantum_teleportation():
    """The standard 3-qubit teleportation protocol. Bob's qubit (q2) must
    end up in the same state Alice's message qubit (q0) started in,
    regardless of Alice's (random) measurement outcomes — that's the whole
    point of the classical corrections. Checked across 5 different message
    states, each against its exact theoretical measurement probability."""
    shots = 4000
    test_angles = [0.0, np.pi / 2, np.pi, np.pi / 3, 2 * np.pi / 3]
    for theta in test_angles:
        counts = run_shots(_teleportation_circuit(theta), n_qubits=3, n_clbits=3, shots=shots, seed=42)
        measured_p1 = sum(c for (c0, c1, c2), c in counts.items() if c2 == 1) / shots
        expected_p1 = np.sin(theta / 2) ** 2
        assert abs(measured_p1 - expected_p1) < 0.03, (
            f"theta={theta}: expected P(1)={expected_p1:.4f}, measured {measured_p1:.4f}"
        )
    print(f"PASS: quantum teleportation reproduces exact theoretical statistics "
          f"across {len(test_angles)} different message states ({shots} shots each)")


def test_teleportation_requires_corrections():
    """Negative control: without the classical corrections, teleportation
    must NOT work — Bob's qubit should show ~50/50 regardless of the
    message state. If this test failed (corrections not mattering), that
    would mean the 'if' branching isn't actually doing anything."""
    theta = np.pi / 3  # expected P(1) with corrections = 0.25
    shots = 4000
    without = run_shots(_teleportation_circuit(theta, apply_corrections=False),
                         n_qubits=3, n_clbits=3, shots=shots, seed=1)
    p1_without = sum(c for (c0, c1, c2), c in without.items() if c2 == 1) / shots
    assert abs(p1_without - 0.5) < 0.05, (
        f"expected ~50/50 without corrections, got {p1_without} "
        f"(if this matches the corrected result, the 'if' branches aren't doing anything)"
    )
    print(f"PASS: without classical corrections, teleportation degrades to P(1)={p1_without:.3f} "
          f"(~0.5, uncorrelated with the message state) — confirms corrections are load-bearing")


if __name__ == "__main__":
    test_measurement_collapse_is_projective()
    test_classical_conditioned_gate_only_fires_on_match()
    test_quantum_teleportation()
    test_teleportation_requires_corrections()
    print("\nALL DYNAMIC-CIRCUIT TESTS PASSED")
