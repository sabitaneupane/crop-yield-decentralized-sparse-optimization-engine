"""
Tests for models/neural_network.py: the 3 layers of weights fit into one flat vector correctly.
"""

import numpy as np

from models import neural_network


def test_number_of_parameters():
    theta = neural_network.init_theta()
    # (20*64 + 64) + (64*32 + 32) + (32*1 + 1) = 1344 + 2080 + 33
    assert len(theta) == 3457


def test_layer_shapes():
    layers = neural_network.unpack(neural_network.init_theta())
    assert layers[0][0].shape == (20, 64)
    assert layers[1][0].shape == (64, 32)
    assert layers[2][0].shape == (32, 1)


def test_prediction_shape():
    X = np.ones((7, 20))
    predictions, outputs = neural_network.forward(neural_network.init_theta(), X)
    assert predictions.shape == (7,)


def test_zero_weights_give_zero_gradient():
    # All-zero weights are a saddle point: the gradient is 0 in every layer
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 20))
    y = rng.normal(size=50)
    y = y - y.mean()
    gradient = neural_network.gradient_mse(np.zeros(3457), X, y)
    assert np.linalg.norm(gradient) < 1e-12
