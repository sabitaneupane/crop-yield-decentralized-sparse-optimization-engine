"""
Tests for optimization/distributed_admm.py: consensus ADMM across nodes (Week 7).
Small made-up data, so no download is needed.
"""

import numpy as np
import pytest

from optimization import distributed_admm, proximal
from models import linear_model, neural_network

rng = np.random.default_rng(0)
true_w = np.zeros(20)
true_w[:3] = [2.0, -1.0, 0.5]                  # only 3 inputs matter


def make_node(n_rows):
    X = rng.normal(size=(n_rows, 20))
    return X, X @ true_w + 0.1 * rng.normal(size=n_rows)


node_data = {"North": make_node(60), "South": make_node(80), "East": make_node(70), "West": make_node(90)}


def centralized_answer(lam):
    """The same problem solved on one machine: (1/N) sum_i MSE_i + lam * |w|."""
    def loss(theta):
        return np.mean([linear_model.loss_mse(theta, X, y) for X, y in node_data.values()])

    def gradient(theta):
        return np.mean([linear_model.gradient_mse(theta, X, y) for X, y in node_data.values()], axis=0)

    theta, losses, nonzeros, runtime = proximal.proximal_gradient_descent(
        loss, gradient, linear_model.init_theta(), 0.05, lam, linear_model.weight_mask(), 5000)
    return theta


def run_linear(backend, lam=0.05, rounds=300):
    return distributed_admm.consensus_admm(
        node_data, linear_model.init_theta(), lam, linear_model.weight_mask(), model="linear",
        rho=1.0, step_size=0.05, local_steps=20, rounds=rounds, backend=backend)


def test_admm_reaches_the_centralized_answer_on_a_convex_problem():
    z, history = run_linear("serial")
    assert np.linalg.norm(z - centralized_answer(0.05)) < 1e-6


def test_admm_finds_the_sparse_pattern():
    z, history = run_linear("serial")
    assert np.all(z[3:20] == 0)                # unused inputs: weight exactly 0
    assert np.all(z[:3] != 0)


def test_residuals_go_to_zero():
    z, history = run_linear("serial")
    assert history["primal_residual"][-1] < 1e-6
    assert history["dual_residual"][-1] < 1e-6


def test_thread_and_process_give_the_same_answer_as_serial():
    serial, h1 = run_linear("serial", rounds=30)
    thread, h2 = run_linear("thread", rounds=30)
    process, h3 = run_linear("process", rounds=30)
    assert np.allclose(serial, thread)
    assert np.allclose(serial, process)


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError):
        run_linear("gpu", rounds=1)


def test_tolerance_stops_early():
    z, history = distributed_admm.consensus_admm(
        node_data, linear_model.init_theta(), 0.05, linear_model.weight_mask(), model="linear",
        rho=1.0, step_size=0.05, local_steps=20, rounds=1000, backend="serial", tolerance=1e-4)
    assert len(history["loss"]) < 1000


def test_network_trains_and_becomes_sparse_across_nodes():
    X = rng.normal(size=(200, 20))
    y = X[:, 0] - X[:, 1] + 0.1 * rng.normal(size=200)
    nodes = {"A": (X[:100], y[:100]), "B": (X[100:], y[100:])}
    mask = proximal.weight_mask(neural_network.layer_sizes)
    z, history = distributed_admm.consensus_admm(
        nodes, neural_network.init_theta(), 0.05, mask, model="mlp",
        rho=1.0, step_size=0.02, local_steps=5, rounds=40, backend="serial")
    assert history["loss"][-1] < history["loss"][0]
    assert history["nonzeros"][-1] < 0.5 * mask.sum()
