"""
Tests for data/crop_data.py: sampling, one-hot encoding, the 70/15/15 split,
standardization and the split of the training rows by region.

A small made-up CSV with the same 10 columns as the real file is written to a
temporary folder, so no download is needed.
"""

import numpy as np
import pandas as pd
import pytest

from data import crop_data

REGIONS = ["North", "South", "East", "West"]
SOILS = ["Chalky", "Clay", "Loam", "Peaty", "Sandy", "Silt"]
CROPS = ["Barley", "Cotton", "Maize", "Rice", "Soybean", "Wheat"]
WEATHER = ["Cloudy", "Rainy", "Sunny"]
SAMPLE = 400


@pytest.fixture(scope="module")
def csv_file(tmp_path_factory):
    """A made-up crop file: 500 rows, the same 10 columns and categories as the real data."""
    rng = np.random.default_rng(0)
    n = 500
    rain = rng.uniform(100, 1000, n)
    fertilizer = rng.random(n) < 0.5
    irrigation = rng.random(n) < 0.5
    frame = pd.DataFrame({
        "Region": rng.choice(REGIONS, n),
        "Soil_Type": rng.choice(SOILS, n),
        "Crop": rng.choice(CROPS, n),
        "Rainfall_mm": rain,
        "Temperature_Celsius": rng.uniform(15, 40, n),
        "Fertilizer_Used": fertilizer,
        "Irrigation_Used": irrigation,
        "Weather_Condition": rng.choice(WEATHER, n),
        "Days_to_Harvest": rng.integers(60, 150, n),
        "Yield_tons_per_hectare": 0.005 * rain + 1.5 * fertilizer + 1.2 * irrigation + rng.normal(0, 0.5, n),
    })
    path = tmp_path_factory.mktemp("data") / "crop_yield.csv"
    frame.to_csv(path, index=False)
    return str(path)


def sort_rows(A):
    """Rows in a fixed order, so two sets of rows can be compared."""
    return A[np.lexsort(A.T[::-1])]


def test_split_is_70_15_15(csv_file):
    train, val, test = crop_data.load_crop_data(sample_size=SAMPLE, data_url=csv_file)
    assert len(train[1]) == 280
    assert len(val[1]) == 60
    assert len(test[1]) == 60


def test_twenty_inputs_after_one_hot_encoding(csv_file):
    nodes, val, test, columns = crop_data.load_crop_data_by_region(sample_size=SAMPLE, data_url=csv_file)
    # 3 numbers + 2 yes/no + region (4-1) + soil (6-1) + crop (6-1) + weather (3-1) = 20
    assert len(columns) == 20
    assert val[0].shape == (60, 20)
    assert columns[:5] == ["Rainfall_mm", "Temperature_Celsius", "Fertilizer_Used",
                           "Irrigation_Used", "Days_to_Harvest"]


def test_standardized_with_the_training_rows_only(csv_file):
    (X_train, y_train), (X_val, y_val), test = crop_data.load_crop_data(sample_size=SAMPLE, data_url=csv_file)
    assert np.allclose(X_train.mean(axis=0), 0, atol=1e-10)
    assert np.allclose(X_train.std(axis=0), 1)
    assert abs(y_train.mean()) < 1e-10 and abs(y_train.std() - 1) < 1e-10
    # validation rows use the TRAINING mean and spread, so they are not exactly centred themselves
    assert np.abs(X_val.mean(axis=0)).max() > 1e-6


def test_regions_join_back_to_the_training_set(csv_file):
    (X_train, y_train), val, test = crop_data.load_crop_data(sample_size=SAMPLE, data_url=csv_file)
    nodes, val_r, test_r, columns = crop_data.load_crop_data_by_region(sample_size=SAMPLE, data_url=csv_file)
    assert list(nodes) == REGIONS
    X_nodes = np.vstack([X for X, y in nodes.values()])
    assert np.array_equal(sort_rows(X_nodes), sort_rows(X_train))
    assert np.array_equal(val_r[0], val[0])            # validation and test rows are not touched
    assert np.array_equal(test_r[0], test[0])


def test_each_region_node_holds_only_its_own_rows(csv_file):
    nodes, val, test, columns = crop_data.load_crop_data_by_region(sample_size=SAMPLE, data_url=csv_file)
    region_columns = [columns.index(f"Region_{name}") for name in ["North", "South", "West"]]
    for name in ["North", "South", "West"]:
        X = nodes[name][0]
        column = X[:, columns.index(f"Region_{name}")]
        assert np.all(column == column[0]) and column[0] > 0      # the one-hot "1", standardized
    # East is the dropped category: all three region columns are at their "0" value
    assert np.all(nodes["East"][0][:, region_columns] < 0)


def test_same_seed_gives_the_same_split(csv_file):
    first = crop_data.load_crop_data(sample_size=SAMPLE, seed=42, data_url=csv_file)
    second = crop_data.load_crop_data(sample_size=SAMPLE, seed=42, data_url=csv_file)
    other = crop_data.load_crop_data(sample_size=SAMPLE, seed=7, data_url=csv_file)
    assert np.array_equal(first[0][0], second[0][0])
    assert not np.array_equal(first[0][0], other[0][0])
