"""
models/neural_network.py - the project model (from Week 3).

A small neural network that predicts crop yield (tons per hectare):
20 inputs -> 64 ReLU -> 32 ReLU -> 1 output  (3,457 parameters).
All parameters live in one flat vector theta, so the same core loop
(optimization/core_loop.py) can train it.
"""

import numpy as np

layer_sizes = [20, 64, 32, 1]


def unpack(theta):
    """Split the flat vector theta into a (W, b) pair for each layer."""
    layers = []
    start = 0
    for i in range(len(layer_sizes) - 1):
        n_in = layer_sizes[i]
        n_out = layer_sizes[i + 1]
        W = theta[start:start + n_in * n_out].reshape(n_in, n_out)
        start = start + n_in * n_out
        b = theta[start:start + n_out]
        start = start + n_out
        layers.append((W, b))
    return layers


def init_theta(seed=42):
    """Random starting parameters (He initialization, biases are zero)."""
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(len(layer_sizes) - 1):
        n_in = layer_sizes[i]
        n_out = layer_sizes[i + 1]
        parts.append((rng.normal(size=(n_in, n_out)) * np.sqrt(2.0 / n_in)).ravel())
        parts.append(np.zeros(n_out))
    return np.concatenate(parts)


def forward(theta, X):
    """Run the network on all rows at once. Returns the predictions and every layer output."""
    layers = unpack(theta)
    outputs = [X]
    a = X
    for i in range(len(layers)):
        W, b = layers[i]
        z = a @ W + b
        if i < len(layers) - 1:
            a = np.maximum(z, 0.0)       # ReLU
        else:
            a = z                        # linear output
        outputs.append(a)
    return a.ravel(), outputs


def loss_mse(theta, X, y):
    """Mean squared error of the network on (X, y)."""
    predictions, outputs = forward(theta, X)
    return np.mean((predictions - y) ** 2)


def gradient_mse(theta, X, y):
    """Gradient of the MSE with respect to the flat vector theta (backpropagation)."""
    layers = unpack(theta)
    predictions, outputs = forward(theta, X)

    delta = (2.0 / len(y)) * (predictions - y).reshape(-1, 1)
    pieces = []
    for i in reversed(range(len(layers))):
        W, b = layers[i]
        pieces.append(np.concatenate([(outputs[i].T @ delta).ravel(), delta.sum(axis=0)]))
        if i > 0:
            delta = (delta @ W.T) * (outputs[i] > 0)      # ReLU derivative
    pieces.reverse()
    return np.concatenate(pieces)
