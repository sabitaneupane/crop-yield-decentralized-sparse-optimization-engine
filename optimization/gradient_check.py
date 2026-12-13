"""
optimization/gradient_check.py - test that a gradient function is correct (from Week 3).

We compare the gradient from our formula (backpropagation) with a
finite-difference estimate: change one parameter a tiny bit up and down,
and see how much the loss changes.
"""

import numpy as np


def numerical_gradient(loss_function, theta, h=1e-6):
    """Finite-difference gradient, one parameter at a time."""
    result = np.zeros(len(theta))
    for i in range(len(theta)):
        theta_plus = theta.copy()
        theta_minus = theta.copy()
        theta_plus[i] += h
        theta_minus[i] -= h
        result[i] = (loss_function(theta_plus) - loss_function(theta_minus)) / (2 * h)
    return result


def check_gradient(loss_function, gradient_function, theta, tolerance=1e-6):
    """Compare my gradient with the numerical one. Returns the relative error and True (pass) or False (fail)."""
    mine = gradient_function(theta)
    numeric = numerical_gradient(loss_function, theta)
    error = np.linalg.norm(mine - numeric) / (np.linalg.norm(mine) + np.linalg.norm(numeric))
    passed = error < tolerance
    return error, passed
