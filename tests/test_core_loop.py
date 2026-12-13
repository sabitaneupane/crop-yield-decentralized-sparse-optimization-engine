"""
Tests for optimization/core_loop.py: plain gradient descent and noise injection.
"""

import numpy as np

from optimization import core_loop
from benchmarks import problems
from models import neural_network

# Small made-up data for the network tests (no download needed)
rng = np.random.default_rng(0)
X = rng.normal(size=(50, 20))
y = rng.normal(size=50)
y = y - y.mean()


def network_loss(theta):
    return neural_network.loss_mse(theta, X, y)


def network_gradient(theta):
    return neural_network.gradient_mse(theta, X, y)


def test_gradient_descent_finds_quadratic_answer():
    theta, losses, grads, path, runtime = core_loop.gradient_descent(
        problems.quadratic_loss, problems.quadratic_gradient, problems.quadratic_start, step_size=0.1)
    assert np.allclose(theta, problems.quadratic_answer, atol=1e-5)


def test_gradient_descent_stops_when_step_is_too_big():
    # Week 2 rule: the step must be below 2/L = 0.2. With 0.3 the loss blows up.
    theta, losses, grads, path, runtime = core_loop.gradient_descent(
        problems.quadratic_loss, problems.quadratic_gradient, problems.quadratic_start,
        step_size=0.3, max_iterations=1000)
    assert losses[-1] > losses[0]


def test_plain_gradient_descent_is_trapped_at_saddle():
    theta, losses, grads, path, runtime = core_loop.gradient_descent(
        problems.saddle_loss, problems.saddle_gradient, problems.saddle_start, step_size=0.1)
    assert np.allclose(theta, problems.saddle_point, atol=1e-5)
    assert abs(losses[-1]) < 1e-8          # stuck at the saddle value 0, not -0.25


def test_noise_injection_escapes_saddle():
    for seed in range(5):
        theta, losses, path, pushes = core_loop.perturbed_gradient_descent(
            problems.saddle_loss, problems.saddle_gradient, problems.saddle_start,
            step_size=0.1, noise_size=0.1, seed=seed)
        assert losses[-1] < -0.2499            # reached a real minimum
        assert len(pushes) == 1


def test_noise_injection_gives_same_result_with_same_seed():
    first = core_loop.perturbed_gradient_descent(
        problems.saddle_loss, problems.saddle_gradient, problems.saddle_start, 0.1, seed=7)
    second = core_loop.perturbed_gradient_descent(
        problems.saddle_loss, problems.saddle_gradient, problems.saddle_start, 0.1, seed=7)
    assert np.array_equal(first[0], second[0])


def test_plain_gradient_descent_stops_at_zero_network_weights():
    theta, losses, grads, path, runtime = core_loop.gradient_descent(
        network_loss, network_gradient, np.zeros(3457), step_size=0.02)
    assert len(losses) == 1                    # "converged" at once, but it is a saddle


def test_noise_injection_does_nothing_when_gradient_is_large():
    start = neural_network.init_theta()
    plain = core_loop.gradient_descent(network_loss, network_gradient, start, 0.01, max_iterations=20)
    noisy = core_loop.perturbed_gradient_descent(network_loss, network_gradient, start, 0.01, max_iterations=20)
    assert noisy[3] == []                      # no pushes
    assert np.array_equal(plain[0], noisy[0])  # exactly the same as plain GD
