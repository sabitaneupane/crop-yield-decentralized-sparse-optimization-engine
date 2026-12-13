"""
optimization/proximal.py - the L1 proximal step that makes weights sparse (Week 6).

We train with   F(theta) = MSE(theta) + lam * sum(|W|)
                          (smooth)       (not smooth at 0)

|W| has no gradient at 0, so it is NOT put in the gradient. After the normal
gradient step we apply its proximal operator, soft-thresholding:

    soft(v, tau) = sign(v) * max(|v| - tau, 0),   tau = step_size * lam

Every weight moves tau closer to 0, and any weight smaller than tau becomes
EXACTLY 0. This is proximal gradient descent (ISTA).
"""

import time
import numpy as np


def soft_threshold(v, tau):
    """L1 shrinkage: move every value tau closer to 0; values inside [-tau, tau] become exactly 0."""
    return np.sign(v) * np.maximum(np.abs(v) - tau, 0.0)


def weight_mask(layer_sizes):
    """
    True for every weight W in the flat vector theta, False for every bias b.
    Only weights are made sparse (biases are few and shift each neuron).
    """
    parts = []
    for i in range(len(layer_sizes) - 1):
        n_in = layer_sizes[i]
        n_out = layer_sizes[i + 1]
        parts.append(np.ones(n_in * n_out, dtype=bool))      # the W part of this layer
        parts.append(np.zeros(n_out, dtype=bool))            # the b part of this layer
    return np.concatenate(parts)


def proximal_gradient_descent(loss_function, gradient_function, theta_start, step_size, lam,
                              mask=None, max_iterations=1000):
    """
    The core loop with the proximal step.

    Each iteration:
      1. gradient step  theta = theta - step_size * gradient(theta)
      2. proximal step  W = soft(W, step_size * lam)     (only where mask is True)

    With lam = 0 the proximal step does nothing, so this is plain gradient descent.
    mask = None means: shrink every parameter.

    Returns:
        theta    - the final parameters
        losses   - smooth loss (MSE) after every iteration
        nonzeros - number of non-zero masked parameters after every iteration
        runtime  - seconds the loop took
    """
    theta = theta_start.copy()
    if mask is None:
        mask = np.ones(len(theta), dtype=bool)
    losses = []
    nonzeros = []

    start_time = time.perf_counter()
    for iteration in range(max_iterations):
        theta = theta - step_size * gradient_function(theta)
        theta[mask] = soft_threshold(theta[mask], step_size * lam)

        losses.append(loss_function(theta))
        nonzeros.append(int(np.sum(theta[mask] != 0)))

    runtime = time.perf_counter() - start_time
    return theta, losses, nonzeros, runtime
