"""
Tests for optimization/proximal.py: the L1 proximal step (Week 6).
"""

import numpy as np

from optimization import proximal
from models import neural_network

rng = np.random.default_rng(0)
X = rng.normal(size=(50, 20))
y = rng.normal(size=50)


def network_loss(theta):
    return neural_network.loss_mse(theta, X, y)


def network_gradient(theta):
    return neural_network.gradient_mse(theta, X, y)


def test_soft_threshold_sets_small_values_to_exactly_zero():
    result = proximal.soft_threshold(np.array([-2.0, -0.3, 0.1, 0.5, 3.0]), 0.5)
    assert np.array_equal(result, [-1.5, 0.0, 0.0, 0.0, 2.5])


def test_soft_threshold_is_the_l1_proximal_operator():
    # prox minimizes  tau*|x| + 0.5*(x - v)^2 ; check against a fine grid search
    grid = np.linspace(-5, 5, 200001)
    for v in [-3.0, -0.2, 0.0, 0.7, 2.5]:
        best = grid[np.argmin(0.4 * np.abs(grid) + 0.5 * (grid - v) ** 2)]
        assert abs(proximal.soft_threshold(np.array([v]), 0.4)[0] - best) < 1e-4


def test_weight_mask_counts_weights_and_biases():
    mask = proximal.weight_mask(neural_network.layer_sizes)
    assert len(mask) == 3457
    assert mask.sum() == 3360          # weights
    assert (~mask).sum() == 97         # biases


def test_lambda_zero_is_plain_gradient_descent():
    start = neural_network.init_theta()
    theta, losses, nonzeros, runtime = proximal.proximal_gradient_descent(
        network_loss, network_gradient, start, 0.02, lam=0.0, max_iterations=5)
    plain = start.copy()
    for i in range(5):
        plain = plain - 0.02 * network_gradient(plain)
    assert np.allclose(theta, plain)


def test_l1_makes_weights_exactly_zero_but_not_biases():
    mask = proximal.weight_mask(neural_network.layer_sizes)
    theta, losses, nonzeros, runtime = proximal.proximal_gradient_descent(
        network_loss, network_gradient, neural_network.init_theta(), 0.02, lam=0.5,
        mask=mask, max_iterations=50)
    assert nonzeros[-1] < 0.1 * mask.sum()      # more than 90% of weights are 0
    assert nonzeros[-1] == np.sum(theta[mask] != 0)
