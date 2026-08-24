"""
Anyon QML — training loop.

Full-batch gradient descent with Adam, evaluated by re-running the actual
simulator (gpu-worker/engine.py) for every sample, every epoch — no
shortcuts, no cached/precomputed "fake" training curve. If this doesn't
actually reduce loss, that's a real result, not a display bug.
"""
import numpy as np
import time

from gradients import parameter_shift_gradient


class Adam:
    def __init__(self, shape, lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.t = 0

    def step(self, params, grad):
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * (grad ** 2)
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def train(X, y, params, n_qubits, epochs=20, lr=0.15, verbose=True):
    """
    X: (n_samples, n_qubits) preprocessed features
    y: (n_samples,) targets in {-1, +1}
    params: initial ansatz parameters (n_layers, n_qubits, 2)
    Returns: trained params, history dict (loss, accuracy per epoch)
    """
    opt = Adam(params.shape, lr=lr)
    history = {"loss": [], "accuracy": [], "epoch_seconds": []}

    for epoch in range(epochs):
        t0 = time.time()
        total_loss = 0.0
        correct = 0
        grad_accum = np.zeros_like(params)

        for x_row, y_i in zip(X, y):
            loss, grad, expval = parameter_shift_gradient(x_row, params, n_qubits, y_i)
            total_loss += loss
            grad_accum += grad
            predicted = 1.0 if expval >= 0 else -1.0
            if predicted == y_i:
                correct += 1

        grad_avg = grad_accum / len(X)
        params = opt.step(params, grad_avg)

        avg_loss = total_loss / len(X)
        accuracy = correct / len(X)
        elapsed = time.time() - t0
        history["loss"].append(avg_loss)
        history["accuracy"].append(accuracy)
        history["epoch_seconds"].append(elapsed)

        if verbose:
            print(f"epoch {epoch+1:3d}/{epochs}  loss={avg_loss:.4f}  "
                  f"accuracy={accuracy:.2%}  ({elapsed:.2f}s)")

    return params, history
