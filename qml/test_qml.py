"""
Anyon QML — smoke test.

Same standard as backend/test/smoke.js: this doesn't just check the code
runs without crashing, it asserts the training loop actually does what it
claims (loss goes down, accuracy goes up, using the real simulator for
every forward pass — no shortcuts).

Run: python3 qml/test_qml.py
"""
import sys
import numpy as np
from sklearn.datasets import make_blobs

from encoding import preprocess, load_csv
from ansatz import init_params
from train import train


def test_learns_on_separable_data():
    X_raw, y_raw = make_blobs(n_samples=24, centers=2, cluster_std=1.0, random_state=42)
    y = np.where(y_raw == 0, -1.0, 1.0)
    X, _ = preprocess(X_raw, n_qubits=2)

    params = init_params(n_qubits=2, n_layers=2, seed=42)
    _, history = train(X, y, params, n_qubits=2, epochs=25, lr=0.2, verbose=False)

    assert history["loss"][-1] < history["loss"][0], (
        f"Loss did not decrease: {history['loss'][0]:.4f} -> {history['loss'][-1]:.4f}"
    )
    assert history["accuracy"][-1] >= 0.9, (
        f"Expected >=90% accuracy on easily-separable data, got {history['accuracy'][-1]:.1%}"
    )
    print(f"PASS: separable-data test — loss {history['loss'][0]:.3f} -> {history['loss'][-1]:.3f}, "
          f"accuracy {history['accuracy'][0]:.1%} -> {history['accuracy'][-1]:.1%}")


def test_csv_upload_path(tmp_path="/tmp/qml_smoke_test.csv"):
    import pandas as pd
    X_raw, y_raw = make_blobs(n_samples=20, centers=2, cluster_std=1.0, random_state=7)
    df = pd.DataFrame(X_raw, columns=["feature_a", "feature_b"])
    df["label"] = np.where(y_raw == 0, "class_a", "class_b")
    df.to_csv(tmp_path, index=False)

    X, y, scaler_info = load_csv(tmp_path, label_column="label", n_qubits=2)
    assert X.shape == (20, 2), f"Unexpected X shape: {X.shape}"
    assert set(np.unique(y)) == {-1.0, 1.0}, f"Labels not mapped to +-1: {np.unique(y)}"
    assert scaler_info["feature_names"] == ["feature_a", "feature_b"]

    params = init_params(n_qubits=2, n_layers=2, seed=7)
    _, history = train(X, y, params, n_qubits=2, epochs=20, lr=0.2, verbose=False)
    assert history["accuracy"][-1] > history["accuracy"][0], "CSV-loaded training did not improve"
    print(f"PASS: CSV upload path — accuracy {history['accuracy'][0]:.1%} -> {history['accuracy'][-1]:.1%}")


def test_gradient_matches_finite_difference():
    """
    Sanity-check the parameter-shift gradient against a plain numerical
    finite-difference gradient on the same circuit. If these disagree, the
    parameter-shift implementation has a real bug, not just a training
    hyperparameter issue.
    """
    from gradients import forward, parameter_shift_gradient

    rng = np.random.default_rng(0)
    x_row = rng.uniform(-1, 1, size=2)
    params = rng.uniform(-np.pi, np.pi, size=(1, 2, 2))
    y_target = 1.0

    _, grad_ps, _ = parameter_shift_gradient(x_row, params, n_qubits=2, y_target=y_target)

    eps = 1e-4
    grad_fd = np.zeros_like(params)
    it = np.nditer(params, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        p_plus = params.copy(); p_plus[idx] += eps
        p_minus = params.copy(); p_minus[idx] -= eps
        e_plus = forward(x_row, p_plus, 2)
        e_minus = forward(x_row, p_minus, 2)
        loss_plus = (e_plus - y_target) ** 2
        loss_minus = (e_minus - y_target) ** 2
        grad_fd[idx] = (loss_plus - loss_minus) / (2 * eps)

    max_diff = np.max(np.abs(grad_ps - grad_fd))
    assert max_diff < 1e-3, f"parameter-shift vs finite-difference gradient mismatch: {max_diff}"
    print(f"PASS: parameter-shift gradient matches finite-difference (max diff {max_diff:.2e})")


if __name__ == "__main__":
    test_gradient_matches_finite_difference()
    test_learns_on_separable_data()
    test_csv_upload_path()
    print("\nALL QML SMOKE TESTS PASSED")
