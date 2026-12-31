"""Simulate every conformer in many orientations and collect one row of measurements per particle."""

from __future__ import annotations

import re
import zlib
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from .imaging import Imaging, measure, random_views
from .structure import read_structure


def simulate_conformer(path: Path, im: Imaging, n_orient: int) -> list[dict]:
    """All particles from one conformer. The seed comes from the file name, so any subset repeats exactly."""
    m = re.match(r"(.+?)_(docked|free)_act(\d+)\.pdb$", path.name)
    if not m:
        raise ValueError(f"unexpected conformer file name: {path.name}")
    atoms = read_structure(path, chains="AB")
    xyz = atoms.xyz / 10
    xyz = xyz - xyz.mean(0)
    rng = np.random.default_rng(zlib.crc32(path.name.encode()))
    label = {"state": m[1], "mode": m[2], "conformer": int(m[3]), "file": path.name}
    found = (measure(image, im) for image in random_views(xyz, atoms.radii_nm(), im, n_orient, rng))
    return [{**label, **f[0]} for f in found if f]


def simulate_library(files: list[Path], im: Imaging, n_orient: int, workers: int) -> pd.DataFrame:
    """Rows come back in file order, whatever order the workers finish in."""
    job = partial(simulate_conformer, im=im, n_orient=n_orient)
    rows = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap(job, sorted(files), chunksize=4), 1):
            rows.extend(r)
            if i % 200 == 0 or i == len(files):
                print(f"  {i}/{len(files)} conformers simulated", flush=True)
    return pd.DataFrame(rows)
