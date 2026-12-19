"""
Tests for optimization/gradient_check.py: every gradient formula matches finite differences.
"""

import numpy as np

from optimization import gradient_check
from benchmarks import problems
from models import neural_network, linear_model

# Small made-up data for the network test (no download needed)
rng = np.random.default_rng(0)
X = rng.normal(size=(20, 20))
y = rng.normal(size=20)


def network_loss(theta):
    return neural_network.loss_mse(theta, X, y)


def network_gradient(theta):
    return neural_network.gradient_mse(theta, X, y)


def wrong_gradient(theta):
    return 2 * problems.quadratic_gradient(theta)


def test_benchmark_gradients():
    error, passed = gradient_check.check_gradient(problems.quadratic_loss, problems.quadratic_gradient, np.array([0.3, -0.7]))
    assert passed
    error, passed = gradient_check.check_gradient(problems.rosenbrock_loss, problems.rosenbrock_gradient, np.array([-1.2, 1.0]))
    assert passed
    error, passed = gradient_check.check_gradient(problems.iris_loss, problems.iris_gradient, np.array([0.5, -0.3, 0.1]))
    assert passed
    error, passed = gradient_check.check_gradient(problems.saddle_loss, problems.saddle_gradient, np.array([0.4, -0.7]))
    assert passed


def test_network_gradient():
    theta = neural_network.init_theta(seed=42)
    error, passed = gradient_check.check_gradient(network_loss, network_gradient, theta)
    assert passed


def test_linear_model_gradient():
    theta = np.random.default_rng(1).normal(size=21)
    error, passed = gradient_check.check_gradient(
        lambda t: linear_model.loss_mse(t, X, y), lambda t: linear_model.gradient_mse(t, X, y), theta)
    assert passed


def test_check_gradient_catches_a_wrong_gradient():
    error, passed = gradient_check.check_gradient(problems.quadratic_loss, wrong_gradient, np.array([0.3, -0.7]))
    assert not passed
