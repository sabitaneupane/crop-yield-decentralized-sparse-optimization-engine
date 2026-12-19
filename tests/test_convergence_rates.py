"""
Tests for the convergence and scalability claims of the final paper (Week 8).

1. Gradient descent on the quadratic bowl shrinks the error by 1 - mu/L = 0.9 per step.
2. The step-size rule of Week 2: alpha < 2/L converges, alpha > 2/L blows up.
3. Consensus ADMM on a convex problem converges at a linear rate (a straight line on a log plot).
4. Splitting the same rows over 1, 2 or 4 nodes gives the same answer.
Small made-up data, so no download is needed.
"""

import numpy as np

from optimization import core_loop, distributed_admm
from benchmarks import problems
from models import linear_model

rng = np.random.default_rng(1)
X = rng.normal(size=(240, 20))
true_w = np.zeros(20)
true_w[:3] = [2.0, -1.0, 0.5]                  # only 3 inputs matter
y = X @ true_w + 0.1 * rng.normal(size=240)


def measured_factor(errors):
    """Fit errors[k] = C * factor**k on a log scale and return the factor per step."""
    k = np.arange(len(errors))
    return np.exp(np.polyfit(k, np.log(errors), 1)[0])


def run_admm(n_nodes, rounds=300):
    """The same 240 rows split into n_nodes equal parts, solved with consensus ADMM."""
    parts = np.array_split(np.arange(len(y)), n_nodes)
    node_data = {f"node{i}": (X[p], y[p]) for i, p in enumerate(parts)}
    return distributed_admm.consensus_admm(
        node_data, linear_model.init_theta(), 0.05, linear_model.weight_mask(), model="linear",
        rho=1.0, step_size=0.05, local_steps=20, rounds=rounds, backend="serial")


def test_gradient_descent_rate_matches_theory_on_the_quadratic():
    theta, losses, grads, path, runtime = core_loop.gradient_descent(
        problems.quadratic_loss, problems.quadratic_gradient, problems.quadratic_start,
        step_size=1 / problems.quadratic_L)
    error = np.linalg.norm(path - problems.quadratic_answer, axis=1)
    theory = 1 - problems.quadratic_mu / problems.quadratic_L          # 0.9
    assert abs(measured_factor(error) - theory) < 0.005
    bound = error[0] * theory ** np.arange(len(error))
    assert np.all(error <= bound + 1e-12)                               # never above the theory bound


def test_step_size_below_two_over_L_converges_and_above_diverges():
    X_bias = np.hstack([X, np.ones((len(y), 1))])
    L = np.linalg.eigvalsh(2 / len(y) * X_bias.T @ X_bias).max()      # largest curvature of the MSE

    def loss(theta):
        return linear_model.loss_mse(theta, X, y)

    def gradient(theta):
        return linear_model.gradient_mse(theta, X, y)

    theta, safe, grads, path, runtime = core_loop.gradient_descent(
        loss, gradient, linear_model.init_theta(), 1.9 / L, max_iterations=3000)
    theta, unsafe, grads, path, runtime = core_loop.gradient_descent(
        loss, gradient, linear_model.init_theta(), 2.1 / L, max_iterations=3000)
    assert safe[-1] < 0.01 * safe[0]
    assert unsafe[-1] > unsafe[0]


def test_admm_converges_at_a_linear_rate_on_a_convex_problem():
    z, history = run_admm(4, rounds=150)
    r = np.array(history["primal_residual"])
    keep = r > 1e-11                           # stop before machine precision flattens the line
    r = r[keep][10:]                           # skip the first rounds, as in the Week 8 notebook
    half = len(r) // 2
    first_half, second_half = measured_factor(r[:half]), measured_factor(r[half:])
    assert first_half < 0.95                   # falls by a fixed factor each round ...
    assert abs(first_half - second_half) < 0.03    # ... and the factor stays the same: a straight line


def test_admm_answer_does_not_depend_on_the_number_of_nodes():
    answers = [run_admm(n_nodes)[0] for n_nodes in [1, 2, 4]]
    assert np.allclose(answers[0], answers[1], atol=1e-6)
    assert np.allclose(answers[0], answers[2], atol=1e-6)
