"""
Anyon QML — data encoding.

Angle encoding: each classical feature x_i becomes a rotation angle on
qubit i (RY(x_i)). This is the standard, simplest encoding used in
PennyLane/Qiskit-ML tutorials — one feature per qubit, so the number of
qubits needed equals the number of features you keep after preprocessing.

This is a real limitation worth being upfront about: angle encoding needs
one qubit per feature, so it doesn't scale past however many qubits your
simulator tier supports (24 inline, 32 on the GPU tier). Amplitude encoding
(packing 2^n features into n qubits) exists and is more qubit-efficient,
but is harder to prepare and not implemented here — flagged in
qml/ROADMAP.md as the natural next step.
"""
import numpy as np


def preprocess(X, n_qubits):
    """
    Reduce/select to n_qubits features and scale to a sensible angle range.

    - If X has more columns than n_qubits, use PCA to reduce to n_qubits
      (requires scikit-learn; this is the same move real QML pipelines make
      to fit high-dimensional data onto a small number of qubits).
    - Standardizes each feature, then scales to roughly [-pi, pi] so the
      encoding rotation actually spans the full range of the gate instead
      of sitting in a tiny linear region near theta=0.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.shape[1] > n_qubits:
        from sklearn.decomposition import PCA
        X = PCA(n_components=n_qubits, random_state=0).fit_transform(X)
    elif X.shape[1] < n_qubits:
        raise ValueError(
            f"Got {X.shape[1]} features but {n_qubits} qubits requested — "
            f"pad your data or reduce n_qubits."
        )

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_scaled = (X - mean) / std
    X_scaled = np.clip(X_scaled, -3, 3) / 3 * np.pi  # spread across [-pi, pi]
    return X_scaled, {"mean": mean, "std": std}


def load_csv(path, label_column, n_qubits):
    """
    Load a CSV of classical data for QML training.

    label_column: name of the column holding the class label (must be
    binary — this whole module targets binary classification via a single
    qubit's <Z> expectation, not multi-class).

    All other numeric columns are treated as features and passed through
    preprocess() (PCA-reduced to n_qubits if there are more of them, then
    standardized and scaled to [-pi, pi]).

    Returns (X, y, scaler_info) where y is in {-1, +1}.
    """
    import pandas as pd

    df = pd.read_csv(path)
    if label_column not in df.columns:
        raise ValueError(f"Column '{label_column}' not found. Columns: {list(df.columns)}")

    y_raw = df[label_column]
    classes = sorted(y_raw.unique())
    if len(classes) != 2:
        raise ValueError(
            f"Expected a binary label column, found {len(classes)} classes: {classes}. "
            f"Multi-class QML isn't implemented — see qml/ROADMAP.md."
        )
    y = np.where(y_raw == classes[0], -1.0, 1.0)

    feature_df = df.drop(columns=[label_column]).select_dtypes(include=[np.number])
    if feature_df.shape[1] == 0:
        raise ValueError("No numeric feature columns found besides the label column.")

    X, scaler_info = preprocess(feature_df.values, n_qubits)
    scaler_info["feature_names"] = list(feature_df.columns)
    scaler_info["classes"] = [str(c) for c in classes]
    return X, y, scaler_info


def encode_column(x_row):
    """One circuit column: RY(x_i) on qubit i for each feature."""
    return [{"type": "RY", "theta": float(xi)} for xi in x_row]
