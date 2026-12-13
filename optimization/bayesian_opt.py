"""
optimization/bayesian_opt.py - black-box tuning of the engine's settings (Week 8).

Some settings, like lam (L1 strength) and rho (ADMM penalty), have NO gradient:
the only way to judge them is to train and look at the validation MSE. Each try
costs a full training run, so we want to find good settings in few tries.

Bayesian optimization (Frazier, 2018):
  1. Try a few random settings.
  2. Fit a Gaussian process (GP) to the results: for every setting it gives a
     guess (mean) and how unsure it is (standard deviation).
  3. Pick the next setting with the highest Expected Improvement (EI):
     a good guess (exploit) OR very unsure (explore).
  4. Try it, add the result, repeat.

random_search is the simple comparison: every try is random.
All settings are searched inside a box (lower, upper) and scaled to [0, 1].
"""

import math
import numpy as np


def _kernel(A, B, length_scale):
    """RBF kernel: settings close to each other get similar results."""
    distance2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=2)
    return np.exp(-0.5 * distance2 / length_scale ** 2)


def gp_predict(X_seen, y_seen, X_new, length_scale=0.2, noise=1e-4):
    """Gaussian-process mean and standard deviation at X_new, from the tries so far."""
    mean_y = y_seen.mean()
    std_y = y_seen.std() if y_seen.std() > 0 else 1.0
    y = (y_seen - mean_y) / std_y

    K = _kernel(X_seen, X_seen, length_scale) + noise * np.eye(len(X_seen))
    K_new = _kernel(X_new, X_seen, length_scale)
    L = np.linalg.cholesky(K)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    mean = K_new @ alpha
    v = np.linalg.solve(L, K_new.T)
    variance = np.maximum(1.0 - np.sum(v ** 2, axis=0), 1e-12)
    return mean * std_y + mean_y, np.sqrt(variance) * std_y


def expected_improvement(mean, std, best):
    """How much better than `best` (lower is better) we expect each point to be."""
    z = (best - mean) / std
    cdf = 0.5 * (1 + np.array([math.erf(value / math.sqrt(2)) for value in z]))
    pdf = np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    return (best - mean) * cdf + std * pdf


def random_search(objective, lower, upper, n_tries=20, seed=42):
    """Try n_tries random settings. Returns all settings tried and their scores."""
    rng = np.random.default_rng(seed)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    settings = lower + rng.random((n_tries, len(lower))) * (upper - lower)
    scores = np.array([objective(x) for x in settings])
    return settings, scores


def bayesian_optimization(objective, lower, upper, n_tries=20, n_random_start=5,
                          n_candidates=2000, seed=42):
    """
    Minimize a black-box objective(x) inside the box [lower, upper].
    Returns all settings tried (in order) and their scores.
    """
    rng = np.random.default_rng(seed)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)

    unit = list(rng.random((n_random_start, len(lower))))        # 1. random start
    scores = [objective(lower + u * (upper - lower)) for u in unit]

    while len(scores) < n_tries:
        candidates = rng.random((n_candidates, len(lower)))
        mean, std = gp_predict(np.array(unit), np.array(scores), candidates)    # 2. fit the GP
        ei = expected_improvement(mean, std, min(scores))
        best_candidate = candidates[np.argmax(ei)]                               # 3. highest EI
        unit.append(best_candidate)
        scores.append(objective(lower + best_candidate * (upper - lower)))       # 4. try it

    settings = lower + np.array(unit) * (upper - lower)
    return settings, np.array(scores)
