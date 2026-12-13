"""
data/crop_data.py - load and prepare the crop-yield data (from Week 3).

The data (1,000,000 rows) is read from data/crop_yield.csv if it is there,
otherwise downloaded from Hugging Face (same file).
We take a random sample, one-hot encode the text columns,
split it 70/15/15 (train / validation / test) and standardize it
using the training rows only.

Week 7: load_crop_data_by_region also splits the TRAINING rows by region
(North, South, East, West), so each region can be one node of the
distributed engine and keep its own rows.
"""

import os

import numpy as np
import pandas as pd

DATA_URL = "https://huggingface.co/datasets/sydniezhao/crop_yield/resolve/main/crop_yield.csv"
LOCAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crop_yield.csv")
# Use the local copy (data/crop_yield.csv) when it exists, otherwise download (e.g. on Colab).
DATA_SOURCE = LOCAL_FILE if os.path.exists(LOCAL_FILE) else DATA_URL
REGIONS = ["North", "South", "East", "West"]


def _prepare(sample_size, seed, data_url):
    """Shared steps: sample, one-hot encode, split 70/15/15, standardize with the training rows."""
    data = pd.read_csv(data_url)
    sample = data.sample(n=sample_size, random_state=seed)

    target = sample["Yield_tons_per_hectare"].to_numpy()
    regions = sample["Region"].to_numpy()
    features = sample.drop(columns=["Yield_tons_per_hectare"])
    features = pd.get_dummies(features, drop_first=True)
    X = features.astype(float).to_numpy()

    order = np.random.default_rng(seed).permutation(len(target))
    n_train = int(0.70 * len(target))
    n_val = int(0.15 * len(target))
    train_index = order[:n_train]
    val_index = order[n_train:n_train + n_val]
    test_index = order[n_train + n_val:]

    X_scaled = (X - X[train_index].mean(axis=0)) / X[train_index].std(axis=0)
    y_scaled = (target - target[train_index].mean()) / target[train_index].std()

    return X_scaled, y_scaled, regions, train_index, val_index, test_index, list(features.columns)


def load_crop_data(sample_size=20000, seed=42, data_url=DATA_SOURCE):
    """Download the crop-yield data, one-hot encode, split 70/15/15 and standardize."""
    X, y, regions, train_index, val_index, test_index, columns = _prepare(sample_size, seed, data_url)
    train = (X[train_index], y[train_index])
    val = (X[val_index], y[val_index])
    test = (X[test_index], y[test_index])
    return train, val, test


def load_crop_data_by_region(sample_size=20000, seed=42, data_url=DATA_SOURCE):
    """
    Same data and split as load_crop_data, but the training rows are cut by region.

    Returns:
        nodes   - {"North": (X, y), "South": (X, y), ...}  training rows of each region
        val     - (X, y) validation rows (all regions, used only to report results)
        test    - (X, y) test rows (all regions, used only to report results)
        columns - names of the 20 input columns
    Joining the four regions gives exactly the training set of load_crop_data.
    """
    X, y, regions, train_index, val_index, test_index, columns = _prepare(sample_size, seed, data_url)
    nodes = {}
    for region in REGIONS:
        rows = train_index[regions[train_index] == region]
        nodes[region] = (X[rows], y[rows])
    val = (X[val_index], y[val_index])
    test = (X[test_index], y[test_index])
    return nodes, val, test, columns
