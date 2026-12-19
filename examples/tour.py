"""
examples/tour.py - every piece of the engine in one short run (about 10 seconds).

No download: it uses the small test problems in benchmarks/ and made-up data.
Run from anywhere:   python examples/tour.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the project folder

from benchmarks import problems                                          # noqa: E402
from models import neural_network, linear_model                          # noqa: E402
from optimization import (bayesian_opt, core_loop, distributed_admm,     # noqa: E402
                          gradient_check, proximal)

rng = np.random.default_rng(42)

# Made-up regression data: 20 inputs, only the first 3 matter (like rainfall, fertilizer, irrigation)
X = rng.normal(size=(400, 20))
true_w = np.zeros(20)
true_w[:3] = [1.1, 0.6, 0.45]
y = X @ true_w + 0.3 * rng.normal(size=400)


def network_loss(theta):
    return neural_network.loss_mse(theta, X, y)


def network_gradient(theta):
    return neural_network.gradient_mse(theta, X, y)


print("1. Gradient check  ", end="")
error, passed = gradient_check.check_gradient(network_loss, network_gradient, neural_network.init_theta())
print(f"network backprop vs finite differences: relative error {error:.1e} -> {'PASS' if passed else 'FAIL'}")

print("2. Step size       ", end="")
X_bias = np.hstack([X, np.ones((len(y), 1))])
L = np.linalg.eigvalsh(2 / len(y) * X_bias.T @ X_bias).max()
results = []
for factor in [1.9, 2.1]:
    theta, losses, grads, path, runtime = core_loop.gradient_descent(
        lambda t: linear_model.loss_mse(t, X, y), lambda t: linear_model.gradient_mse(t, X, y),
        linear_model.init_theta(), factor / L, max_iterations=500)
    results.append("converges" if losses[-1] < losses[0] else "diverges")
print(f"linear model L = {L:.2f}, limit 2/L = {2 / L:.3f}: 1.9/L {results[0]}, 2.1/L {results[1]}")

print("3. Core loop       ", end="")
theta, losses, grads, path, runtime = core_loop.gradient_descent(
    problems.quadratic_loss, problems.quadratic_gradient, problems.quadratic_start, 1 / problems.quadratic_L)
error = np.linalg.norm(path - problems.quadratic_answer, axis=1)
rate = np.exp(np.polyfit(np.arange(len(error)), np.log(error), 1)[0])
print(f"quadratic bowl: {len(losses)} iterations, error x {rate:.3f} per step "
      f"(theory 1 - mu/L = {1 - problems.quadratic_mu / problems.quadratic_L:.3f})")

print("4. Saddle escape   ", end="")
plain = core_loop.gradient_descent(problems.saddle_loss, problems.saddle_gradient, problems.saddle_start, 0.1)
noisy = core_loop.perturbed_gradient_descent(problems.saddle_loss, problems.saddle_gradient,
                                             problems.saddle_start, 0.1, noise_size=0.1)
print(f"plain GD stuck at loss {plain[1][-1]:.2f} (saddle); one random push -> loss {noisy[1][-1]:.2f} (minimum)")

print("5. L1 proximal step", end=" ")
mask = proximal.weight_mask(neural_network.layer_sizes)
theta, losses, nonzeros, runtime = proximal.proximal_gradient_descent(
    network_loss, network_gradient, neural_network.init_theta(), 0.02, lam=0.03, mask=mask, max_iterations=600)
print(f"network, lambda 0.03: non-zero weights {mask.sum():,} -> {nonzeros[-1]:,}, training MSE {losses[-1]:.3f}")

print("6. Consensus ADMM  ", end="")
parts = np.array_split(np.arange(len(y)), 4)
nodes = {name: (X[p], y[p]) for name, p in zip(["North", "South", "East", "West"], parts)}
z, history = distributed_admm.consensus_admm(
    nodes, linear_model.init_theta(), 0.05, linear_model.weight_mask(), model="linear",
    rho=1.0, step_size=0.05, local_steps=20, rounds=200, backend="thread")
central, *_ = proximal.proximal_gradient_descent(
    lambda t: linear_model.loss_mse(t, X, y), lambda t: linear_model.gradient_mse(t, X, y),
    linear_model.init_theta(), 0.05, 0.05, linear_model.weight_mask(), 5000)
print(f"4 nodes, no rows shared: distance to the pooled answer {np.linalg.norm(z - central):.1e}, "
      f"inputs kept {np.flatnonzero(z[:20]).tolist()}")

print("7. Tuning          ", end="")
bowl = lambda s: (s[0] - 0.3) ** 2 + (s[1] + 0.5) ** 2                      # noqa: E731
settings, scores = bayesian_opt.bayesian_optimization(bowl, [-1, -1], [1, 1], n_tries=20)
best = settings[np.argmin(scores)]
print(f"Bayesian optimization on a test bowl, 20 tries: best ({best[0]:.2f}, {best[1]:.2f}), true (0.30, -0.50)")
