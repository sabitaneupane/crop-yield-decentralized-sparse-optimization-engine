"""
Tests for optimization/bayesian_opt.py: black-box tuning (Week 8).
"""

import numpy as np

from optimization import bayesian_opt


def bowl(x):
    """A black box with its best point at (0.3, -0.5)."""
    return (x[0] - 0.3) ** 2 + (x[1] + 0.5) ** 2


def test_gp_passes_through_the_points_it_has_seen():
    X = np.array([[0.1, 0.2], [0.5, 0.5], [0.9, 0.1]])
    y = np.array([1.0, -2.0, 0.5])
    mean, std = bayesian_opt.gp_predict(X, y, X)
    assert np.allclose(mean, y, atol=1e-2)
    assert np.all(std < 0.05)


def test_gp_is_unsure_far_from_the_data():
    X = np.array([[0.1, 0.1]])
    mean, std = bayesian_opt.gp_predict(X, np.array([1.0, 2.0])[:1], np.array([[0.1, 0.1], [0.9, 0.9]]))
    assert std[1] > std[0]


def test_bayesian_optimization_finds_the_bowl_minimum():
    settings, scores = bayesian_opt.bayesian_optimization(bowl, [-1, -1], [1, 1], n_tries=25)
    assert scores.min() < 0.01


def test_bayesian_optimization_beats_random_search_on_the_bowl():
    s_bo, bo = bayesian_opt.bayesian_optimization(bowl, [-1, -1], [1, 1], n_tries=20)
    s_rs, rs = bayesian_opt.random_search(bowl, [-1, -1], [1, 1], n_tries=20)
    assert bo.min() < rs.min()
