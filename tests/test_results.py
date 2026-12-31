"""The published tables must follow from the published particles."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from afmsim.cli import analyse

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("setting", ["air", "liquid"])
def test_published_tables_are_reproduced(setting, tmp_path):
    published = ROOT / "results" / setting
    system = yaml.safe_load((ROOT / "config" / "tms.yaml").read_text())
    analyse(pd.read_csv(published / "particles.csv.gz"), system, tmp_path)
    for name in ("accuracy", "confusion", "pairwise", "power"):
        new, old = pd.read_csv(tmp_path / f"{name}.csv"), pd.read_csv(published / f"{name}.csv")
        pd.testing.assert_frame_equal(new, old, atol=0.02)
