"""
models/linear_model.py - a linear model, used as a CONVEX check (Week 7).

prediction = X @ w + b,   theta = [w (20 numbers), b]   (21 parameters)

With MSE (+ L1) the loss is convex, so there is one best answer and we can
check that the distributed engine finds exactly the same answer as the
centralized one. The neural network is not convex, so it cannot show this.
"""

import numpy as np

n_inputs = 20


def init_theta(seed=42):
    """Start from all zeros (the loss is convex, so the start does not change the answer)."""
    return np.zeros(n_inputs + 1)


def weight_mask():
    """True for the 20 weights w, False for the bias b."""
    mask = np.ones(n_inputs + 1, dtype=bool)
    mask[-1] = False
    return mask


def predict(theta, X):
    return X @ theta[:-1] + theta[-1]


def loss_mse(theta, X, y):
    """Mean squared error of the linear model."""
    return np.mean((predict(theta, X) - y) ** 2)


def gradient_mse(theta, X, y):
    """Gradient of the MSE: 2/n * X^T (prediction - y), and the same for the bias."""
    error = predict(theta, X) - y
    return np.concatenate([(2.0 / len(y)) * (X.T @ error), [2.0 * np.mean(error)]])
