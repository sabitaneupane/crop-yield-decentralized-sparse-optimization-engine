"""
optimization/core_loop.py - the core iterative loops of the engine.

1. gradient_descent            - plain gradient descent (Weeks 3-4)
2. perturbed_gradient_descent  - gradient descent + noise injection to escape saddle points (Week 5)

The loops work on ANY problem. You give them:
- a loss function       loss_function(theta) -> number
- a gradient function   gradient_function(theta) -> vector
- a starting point      theta_start
- a step size           step_size
"""

import time
import numpy as np


def gradient_descent(loss_function, gradient_function, theta_start, step_size,
                     max_iterations=10000, tolerance=1e-6):
    """
    The core iterative loop of the engine.

    Repeat:  theta = theta - step_size * gradient(theta)
    Stop when the gradient is very small (converged) or after max_iterations.

    Returns:
        theta      - the final parameters
        losses     - loss at every iteration
        grad_norms - size of the gradient at every iteration
        path       - theta at every iteration (to draw the path on a plot)
        runtime    - seconds the loop took
    """
    theta = theta_start.copy()
    losses = []
    grad_norms = []
    path = [theta.copy()]

    start_time = time.perf_counter()
    for iteration in range(max_iterations):
        gradient = gradient_function(theta)
        grad_norm = np.linalg.norm(gradient)

        losses.append(loss_function(theta))
        grad_norms.append(grad_norm)

        # Stop when we are at the bottom (gradient almost zero)
        if grad_norm < tolerance:
            break

        # Stop if the loss blows up (step size too big)
        if not np.isfinite(losses[-1]) or losses[-1] > 1e10:
            break

        # The update step
        theta = theta - step_size * gradient
        path.append(theta.copy())

    runtime = time.perf_counter() - start_time
    return theta, losses, grad_norms, np.array(path), runtime


def perturbed_gradient_descent(loss_function, gradient_function, theta_start, step_size,
                               noise_size=0.1, gradient_threshold=1e-3, max_iterations=10000, seed=42):
    """
    Week 5: gradient descent with NOISE INJECTION, to escape saddle points.

    Same as gradient_descent, with one extra rule:
      When the gradient is very small, we may be at a saddle point (flat, but NOT the bottom).
      - First time:  push theta in a random direction (length noise_size) and keep going.
      - Second time: we already pushed, so this flat point is a real minimum. Stop.

    Returns:
        theta  - the final parameters
        losses - loss at every iteration
        path   - theta at every iteration
        pushes - the iterations where a push happened
    """
    rng = np.random.default_rng(seed)
    theta = theta_start.copy()
    losses = []
    path = [theta.copy()]
    pushes = []

    for iteration in range(max_iterations):
        gradient = gradient_function(theta)
        losses.append(loss_function(theta))

        if np.linalg.norm(gradient) < gradient_threshold:
            # Flat again after a push: a real minimum, so stop
            if len(pushes) > 0:
                break

            # Flat for the first time: push in a random direction
            direction = rng.normal(size=len(theta))
            direction = direction / np.linalg.norm(direction)
            theta = theta + noise_size * direction
            pushes.append(iteration)
        else:
            # Normal step downhill
            theta = theta - step_size * gradient

        path.append(theta.copy())

    return theta, losses, np.array(path), pushes
