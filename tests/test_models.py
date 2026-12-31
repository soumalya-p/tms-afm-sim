"""Structure handling and placement of the Act module, on small made-up molecules."""

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from afmsim.models import entry_version, sample_act
from afmsim.structure import Atoms, read_structure, superpose, write_pdb

ACT = {
    "anchor_core": 50,
    "tether_fraction": 0.85,
    "clash_distance": 3.0,
    "clash_tolerance": 10,
    "contact_distance": 4.5,
    "min_contacts": 5,
}


def blob(first, n, seed, chain="A"):
    """A ball of CA atoms on a 3.8 A lattice."""
    g = np.arange(-4, 5) * 3.8
    xyz = np.array(np.meshgrid(g, g, g)).reshape(3, -1).T
    xyz = xyz[np.argsort((xyz**2).sum(1))][:n] + np.random.default_rng(seed).normal(0, 0.1, (n, 3))
    xyz = xyz[::-1]
    return Atoms(
        name=np.full(n, "CA"),
        resname=np.full(n, "ALA"),
        chain=np.full(n, chain),
        resid=np.arange(first, first + n),
        element=np.full(n, "C"),
        hetero=np.zeros(n, bool),
        xyz=xyz,
    )


def test_superpose_recovers_a_known_move():
    a = blob(1, 50, 0)
    R = Rotation.from_euler("xyz", [30, 40, 50], degrees=True).as_matrix()
    b = a.moved(R, np.array([5.0, -3.0, 9.0]))
    back, rmsd, n = superpose(a, b, 1, 50)
    assert n == 50
    assert rmsd < 1e-9
    assert np.allclose(back.xyz, b.xyz)


def test_pdb_round_trip(tmp_path):
    a = blob(1, 50, 0) + blob(100, 30, 1, chain="B")
    write_pdb(tmp_path / "x.pdb", a)
    b = read_structure(tmp_path / "x.pdb", chains="AB")
    assert np.allclose(a.xyz, b.xyz, atol=6e-4)
    assert list(a.resid) == list(b.resid) and list(a.chain) == list(b.chain) and list(a.name) == list(b.name)


def test_several_chains_give_a_warning(tmp_path):
    write_pdb(tmp_path / "x.pdb", blob(1, 50, 0) + blob(1, 50, 1, chain="B"))
    with pytest.warns(UserWarning, match="2 protein chains"):
        read_structure(tmp_path / "x.pdb")
    assert len(read_structure(tmp_path / "x.pdb", chains="A")) == 50


@pytest.mark.parametrize("mode", ["docked", "free"])
def test_act_placements_obey_the_rules(mode):
    core, act = blob(1, 50, 0), blob(75, 40, 1)
    tree = cKDTree(core.xyz)
    reach = 0.85 * 25 * 3.8
    placements = list(sample_act(core, act, mode, 20, ACT, seed=3))
    assert len(placements) == 20
    for placed, record in placements:
        d, _ = tree.query(placed.xyz)
        assert (d < 3.0).sum() <= 10
        assert ((d < 4.5).sum() >= 5) == (mode == "docked")
        assert np.linalg.norm(placed.ca()[75] - core.ca()[50]) <= reach + 0.1
        assert record["tether_A"] <= reach + 0.1
        inner = np.linalg.norm(placed.xyz[0] - placed.xyz[-1])
        assert inner == pytest.approx(np.linalg.norm(act.xyz[0] - act.xyz[-1]))


def test_same_seed_same_placements():
    core, act = blob(1, 50, 0), blob(75, 40, 1)
    a, b = ([p.xyz for p, _ in sample_act(core, act, "free", 3, ACT, seed=5)] for _ in range(2))
    assert np.array_equal(a, b)


def test_entry_version(tmp_path):
    f = tmp_path / "x.cif"
    f.write_text("1 'Structure model' 1 0 2025-07-02 ? \n2 'Structure model' 2 0 2025-09-03 ? \n")
    assert entry_version(f) == "2.0"
