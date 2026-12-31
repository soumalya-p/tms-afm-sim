"""The statistics must score at chance when there is nothing to find, and well when there is."""

import numpy as np
import pandas as pd
import pytest

from afmsim.imaging import FEATURES
from afmsim.separability import accuracy, cross_validate, power


def table(shift, conformers=60, views=10, seed=0, conformer_spread=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for s, state in enumerate(["A", "B"]):
        for c in range(conformers):
            centre = rng.normal(0, conformer_spread, len(FEATURES)) if conformer_spread else 0
            for _ in range(views):
                values = rng.normal(0, 1, len(FEATURES)) + centre + shift * s
                rows.append({"state": state, "file": f"{state}{c}", **dict(zip(FEATURES, values, strict=True))})
    return pd.DataFrame(rows)


def test_no_difference_scores_at_chance():
    r = accuracy(table(0.0), "state")
    assert r["low"] - 0.03 < 0.5 < r["high"] + 0.03


def test_large_difference_is_found():
    assert accuracy(table(2.0), "state")["accuracy"] > 0.95


def test_views_of_one_conformer_do_not_leak():
    """Conformers differ strongly from each other but the states do not, so the score must stay near chance."""
    r = accuracy(table(0.0, conformers=100, conformer_spread=3.0), "state")
    assert r["accuracy"] == pytest.approx(0.5, abs=0.12)


def test_folds_repeat_exactly():
    df = table(0.5)
    assert (cross_validate(df, "state") == cross_validate(df, "state")).all()


def test_power_behaves():
    flat = power(table(0.0, conformers=200), [("A", "B")], [100], mixes=(1.0,))["power"].iloc[0]
    strong = power(table(1.0), [("A", "B")], [20, 100], mixes=(1.0,))["power"]
    assert flat < 0.25
    assert strong.is_monotonic_increasing and strong.iloc[-1] > 0.95
