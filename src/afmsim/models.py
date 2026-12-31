"""Build the tMS models: a full-length base model, one core per conformation, and sampled Act positions."""

from __future__ import annotations

import csv
import re
import urllib.request
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .structure import Atoms, read_structure, superpose, write_pdb

CA_CA = 3.8  # angstrom between neighbouring CA atoms in an extended chain


def fetch(system: dict, folder: Path) -> None:
    """Download the crystal structures that are not already in `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    needed = {system["base"]["pdb"], system["base"]["arm"]["pdb"]}
    needed |= {s["pdb"] for s in system["states"].values() if "pdb" in s}
    for code in sorted(needed):
        path = folder / f"{code}.cif"
        if not path.exists():
            print(f"downloading {code} from the PDB")
            urllib.request.urlretrieve(f"https://files.rcsb.org/download/{code}.cif", path)
        found, expected = entry_version(path), system["pdb_versions"][code]
        if found != expected:
            warnings.warn(
                f"{code} is now version {found}; the published results used {expected}. Results may differ slightly.",
                stacklevel=2,
            )


def entry_version(path: Path) -> str:
    """Latest version of a PDB entry, read from its revision history. Authors can replace coordinates."""
    versions = re.findall(r"^\s*\d+ +'Structure model' +(\d+) +(\d+) +\d{4}-\d\d-\d\d", path.read_text(), re.M)
    return "{}.{}".format(*max((int(a), int(b)) for a, b in versions)) if versions else "unknown"


def build_base(system: dict, folder: Path) -> Atoms:
    """8SSC (the only full-length structure) plus the N-terminal arm that it lacks, taken from 9CBP."""
    base, arm = system["base"], system["base"]["arm"]
    full = read_structure(folder / f"{base['pdb']}.cif", base["chain"]).protein()
    donor = read_structure(folder / f"{arm['pdb']}.cif", arm["chain"]).protein()
    moved, rmsd, n = superpose(donor, full, *arm["fit"])
    print(f"N-terminal arm: superposed on residues {arm['fit'][0]}-{arm['fit'][1]}, RMSD {rmsd:.2f} A over {n} CA")
    return moved.residues(*arm["residues"]).with_chain("A") + full.with_chain("A")


def build_core(name: str, system: dict, base: Atoms, folder: Path) -> Atoms:
    """Everything except Act, in one crystal conformation. Missing N-terminal parts come from the base model."""
    state = system["states"][name]
    last = system["act"]["anchor_core"]
    if "pdb" not in state:
        return base.residues(1, last)
    own = read_structure(folder / f"{state['pdb']}.cif", state["chain"]).protein().residues(*state["own"])
    own = own.with_chain("A")
    if "borrow" not in state:
        return own
    moved, rmsd, n = superpose(base, own, *state["fit"])
    print(f"{name}: residues {state['borrow'][0]}-{state['borrow'][1]} added, RMSD {rmsd:.2f} A over {n} CA")
    return moved.residues(*state["borrow"]) + own


def sample_act(core: Atoms, act: Atoms, mode: str, n: int, cfg: dict, seed: int, max_trials: int = 200_000):
    """Yield `n` allowed placements of the rigid Act module as (Act atoms, record).

    docked: Act slides outward from its anchor in 2 A steps and stops at the first position without
            clashes; it is kept only if it touches the core.
    free:   Act sits at a random distance within reach of the linker and does not touch the core.
    """
    if mode not in ("docked", "free"):
        raise ValueError(f"mode must be 'docked' or 'free', not {mode!r}")
    rng = np.random.default_rng(seed)
    first = int(act.resid.min())
    p_core, p_act = core.ca()[cfg["anchor_core"]], act.ca()[first]
    reach = cfg["tether_fraction"] * (first - cfg["anchor_core"]) * CA_CA
    tree, body = cKDTree(core.xyz), act.xyz - p_act
    contact = cfg["contact_distance"]

    def close(xyz, cutoff):
        d, _ = tree.query(xyz, distance_upper_bound=cutoff)
        return int((d < cutoff).sum())

    found = trials = 0
    while found < n:
        trials += 1
        if trials > max_trials:
            raise RuntimeError(f"only {found} of {n} placements found in {max_trials} trials")
        R = Rotation.random(random_state=rng.integers(1 << 31)).as_matrix()
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        turned = body @ R.T
        if mode == "docked":
            for t in np.arange(0.0, reach + 0.1, 2.0):
                pos = p_core + v * t
                if close(turned + pos, cfg["clash_distance"]) <= cfg["clash_tolerance"]:
                    break
            else:
                continue
        else:
            pos = p_core + v * reach * rng.random()
            if close(turned + pos, cfg["clash_distance"]) > cfg["clash_tolerance"]:
                continue
        xyz = turned + pos
        contacts = close(xyz, contact)
        if (contacts >= cfg["min_contacts"]) != (mode == "docked"):
            continue
        found += 1
        everything = np.vstack([core.xyz, xyz])
        rg = np.sqrt(((everything - everything.mean(0)) ** 2).sum(1).mean())
        placed = act.with_chain("B")
        placed.xyz = xyz
        yield (
            placed,
            {
                "conformer": found,
                "act_core_contacts": contacts,
                "clash_atoms": close(xyz, cfg["clash_distance"]),
                "tether_A": round(float(np.linalg.norm(pos - p_core)), 1),
                "rg_nm": round(rg / 10, 2),
            },
        )


def build_library(system: dict, pdb_dir: Path, out: Path, n_per_mode: int) -> list[Path]:
    """Write every conformer as a PDB file, plus one table describing them all."""
    out.mkdir(parents=True, exist_ok=True)
    base = build_base(system, pdb_dir)
    act = base.residues(*system["act"]["residues"])
    files, rows = [], []
    for state in system["states"]:
        core = build_core(state, system, base, pdb_dir)
        for mode in ("docked", "free"):
            for placed, rec in sample_act(core, act, mode, n_per_mode, system["act"], system["act"]["seed"]):
                path = out / f"{state}_{mode}_act{rec['conformer']:04d}.pdb"
                write_pdb(path, core + placed)
                files.append(path)
                rows.append({"state": state, "mode": mode, "file": path.name, **rec})
        print(f"{state}: {2 * n_per_mode} conformers written")
    with open(out / "library.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return files
