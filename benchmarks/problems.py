"""
benchmarks/problems.py - small (low-dimensional) test problems for the engine.

Each problem has a KNOWN best answer, so we can check that the loop
really finds it. All of them have only 2 or 3 parameters, so we can
draw the path of the loop on a picture.

1. Quadratic bowl (2 parameters)  - easy, convex, answer (1, 2)
2. Rosenbrock (2 parameters)      - hard curved valley, answer (1, 1)
3. Iris logistic regression       - real benchmark dataset, 2 features + bias = 3 parameters
4. Saddle (two-valley) function    - saddle at (0, 0), answers (-1, 0) and (1, 0)  (Week 5)
"""

import numpy as np
from sklearn.datasets import load_iris


# ---------------------------------------------------------------
# 1. Quadratic bowl:  f = 0.5 * ((t0 - 1)^2 + 10 * (t1 - 2)^2)
#    Steep in one direction (10) and flat in the other (1).
#    Smoothness constant L = 10, strong convexity mu = 1.
# ---------------------------------------------------------------
quadratic_start = np.array([-4.0, -1.0])
quadratic_answer = np.array([1.0, 2.0])
quadratic_L = 10.0
quadratic_mu = 1.0


def quadratic_loss(theta):
    """Quadratic bowl. Lowest value 0 at (1, 2)."""
    return 0.5 * ((theta[0] - 1) ** 2 + 10 * (theta[1] - 2) ** 2)


def quadratic_gradient(theta):
    """Gradient of the quadratic bowl."""
    return np.array([theta[0] - 1, 10 * (theta[1] - 2)])


# ---------------------------------------------------------------
# 2. Rosenbrock:  f = 100 * (t1 - t0^2)^2 + (1 - t0)^2
#    A long, curved, narrow valley. Not convex.
#    Classic start point (-1.2, 1). Lowest value 0 at (1, 1).
# ---------------------------------------------------------------
rosenbrock_start = np.array([-1.2, 1.0])
rosenbrock_answer = np.array([1.0, 1.0])


def rosenbrock_loss(theta):
    """Rosenbrock function (2D). Lowest value 0 at (1, 1)."""
    return 100.0 * (theta[1] - theta[0] ** 2) ** 2 + (1 - theta[0]) ** 2


def rosenbrock_gradient(theta):
    """Gradient of the 2D Rosenbrock function."""
    d0 = -400.0 * theta[0] * (theta[1] - theta[0] ** 2) - 2.0 * (1 - theta[0])
    d1 = 200.0 * (theta[1] - theta[0] ** 2)
    return np.array([d0, d1])


# ---------------------------------------------------------------
# 3. Iris logistic regression (real benchmark dataset)
#    Two flower types: versicolor (0) and virginica (1).
#    Two features: petal length and petal width (standardized).
#    Parameters: theta = [w1, w2, b]
# ---------------------------------------------------------------
iris = load_iris()
keep = iris.target > 0                       # keep versicolor and virginica only
iris_X = iris.data[keep][:, 2:4]             # petal length, petal width
iris_y = (iris.target[keep] == 2).astype(float)

# Standardize the two features (mean 0, standard deviation 1)
iris_X = (iris_X - iris_X.mean(axis=0)) / iris_X.std(axis=0)

iris_start = np.zeros(3)


def iris_loss(theta):
    """Average logistic loss (cross-entropy) on the Iris data."""
    z = iris_X @ theta[:2] + theta[2]
    return np.mean(np.logaddexp(0, z) - iris_y * z)


def iris_gradient(theta):
    """Gradient of the average logistic loss."""
    z = iris_X @ theta[:2] + theta[2]
    p = 1 / (1 + np.exp(-z))                 # predicted probability
    error = p - iris_y
    return np.array([np.mean(error * iris_X[:, 0]),
                     np.mean(error * iris_X[:, 1]),
                     np.mean(error)])


def iris_accuracy(theta):
    """Share of flowers classified correctly."""
    z = iris_X @ theta[:2] + theta[2]
    predictions = (z > 0).astype(float)
    return np.mean(predictions == iris_y)


# ---------------------------------------------------------------
# 4. Saddle benchmark (Week 5):  f = x^4/4 - x^2/2 + y^2/2
#    Saddle point at (0, 0) with f = 0: a hill along x, a valley along y.
#    Two real minima at (-1, 0) and (1, 0) with f = -0.25.
#    Starting on the line x = 0, the x-gradient is always 0,
#    so plain gradient descent slides straight into the saddle and stops.
# ---------------------------------------------------------------
saddle_start = np.array([0.0, 1.0])
saddle_point = np.array([0.0, 0.0])
saddle_minima = np.array([[-1.0, 0.0], [1.0, 0.0]])
saddle_best_loss = -0.25


def saddle_loss(theta):
    """Two-valley function. Saddle at (0, 0), minima at (-1, 0) and (1, 0)."""
    x = theta[0]
    y = theta[1]
    return x ** 4 / 4 - x ** 2 / 2 + y ** 2 / 2


def saddle_gradient(theta):
    """Gradient of the two-valley function."""
    x = theta[0]
    y = theta[1]
    return np.array([x ** 3 - x, y])


def saddle_hessian(theta):
    """Second derivatives (curvature). A negative eigenvalue means a saddle, not a minimum."""
    x = theta[0]
    return np.array([[3 * x ** 2 - 1, 0.0],
                     [0.0, 1.0]])
