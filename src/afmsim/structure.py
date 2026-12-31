"""Read, select, superpose and write protein structures (PDB and mmCIF). Coordinates are in angstrom."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WATER = {"HOH", "WAT", "DOD"}

# van der Waals radii in nm; anything not listed is treated as carbon
VDW_NM = {"C": 0.17, "N": 0.155, "O": 0.152, "S": 0.18, "P": 0.18, "ZN": 0.139, "CO": 0.20, "FE": 0.20}


@dataclass
class Atoms:
    """A set of atoms stored as parallel arrays."""

    name: np.ndarray
    resname: np.ndarray
    chain: np.ndarray
    resid: np.ndarray
    element: np.ndarray
    hetero: np.ndarray
    xyz: np.ndarray

    def __len__(self) -> int:
        return len(self.xyz)

    def __getitem__(self, key) -> Atoms:
        return Atoms(*(getattr(self, f)[key] for f in self.__dataclass_fields__))

    def __add__(self, other: Atoms) -> Atoms:
        return Atoms(*(np.concatenate([getattr(self, f), getattr(other, f)]) for f in self.__dataclass_fields__))

    def residues(self, first: int, last: int) -> Atoms:
        """Atoms whose residue number lies in [first, last]."""
        return self[(self.resid >= first) & (self.resid <= last)]

    def protein(self, chain: str | None = None) -> Atoms:
        """Polymer atoms (no ligands), optionally from one chain."""
        keep = ~self.hetero
        if chain is not None:
            keep &= self.chain == chain
        return self[keep]

    def moved(self, rotation: np.ndarray, shift: np.ndarray) -> Atoms:
        out = self[np.arange(len(self))]
        out.xyz = self.xyz @ rotation.T + shift
        return out

    def with_chain(self, chain: str) -> Atoms:
        out = self[np.arange(len(self))]
        out.chain = np.full(len(self), chain)
        return out

    def ca(self) -> dict[int, np.ndarray]:
        """First CA position of every residue."""
        out: dict[int, np.ndarray] = {}
        for i in np.where((self.name == "CA") & ~self.hetero)[0]:
            out.setdefault(int(self.resid[i]), self.xyz[i])
        return out

    def radii_nm(self) -> np.ndarray:
        return np.array([VDW_NM.get(e, 0.17) for e in self.element])


def _parse_cif(lines: list[str]) -> list[tuple]:
    cols = [line.split(".", 1)[1].strip() for line in lines if line.startswith("_atom_site.")]
    c = {n: i for i, n in enumerate(cols)}
    rows, first_model = [], None
    for line in lines:
        if not line.startswith(("ATOM", "HETATM")):
            continue
        f = line.split()
        if len(f) < len(cols):
            continue
        model = f[c["pdbx_PDB_model_num"]] if "pdbx_PDB_model_num" in c else "1"
        first_model = first_model or model
        if model != first_model:
            continue
        rows.append(
            (
                f[c["label_atom_id"]].strip("\"'"),
                f[c["label_comp_id"]],
                f[c["auth_asym_id"]],
                int(f[c["auth_seq_id"]]),
                f[c["type_symbol"]].upper(),
                f[0] == "HETATM",
                [float(f[c[k]]) for k in ("Cartn_x", "Cartn_y", "Cartn_z")],
            )
        )
    return rows


def _parse_pdb(lines: list[str]) -> list[tuple]:
    rows = []
    for line in lines:
        if line.startswith("ENDMDL"):
            break
        if line.startswith(("ATOM", "HETATM")):
            rows.append(
                (
                    line[12:16].strip(),
                    line[17:20].strip(),
                    line[21],
                    int(line[22:26]),
                    (line[76:78].strip() or line[12:14].strip()).upper(),
                    line.startswith("HETATM"),
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                )
            )
    return rows


def read_structure(path: str | Path, chains: str | None = None) -> Atoms:
    """Read the first model of a .pdb or .cif file, without waters or hydrogens.

    A crystal file often holds several copies of a molecule. Simulating all of them as one particle is
    almost never wanted, so a warning is given when more than one protein chain is read and `chains`
    was not set.
    """
    path = Path(path)
    lines = path.read_text().splitlines()
    rows = _parse_cif(lines) if path.suffix.lower() in (".cif", ".mmcif") else _parse_pdb(lines)
    rows = [r for r in rows if r[1] not in WATER and r[4] not in ("H", "D")]
    if chains:
        rows = [r for r in rows if r[2] in chains]
    if not rows:
        raise ValueError(f"no atoms read from {path} (chains={chains})")
    name, resname, chain, resid, element, hetero, xyz = zip(*rows, strict=True)
    atoms = Atoms(*map(np.array, (name, resname, chain, resid, element, hetero)), xyz=np.array(xyz, float))
    found = sorted(set(atoms.protein().chain))
    if chains is None and len(found) > 1:
        warnings.warn(
            f"{path.name} holds {len(found)} protein chains ({', '.join(found)}), read as ONE object. "
            "Pass chains='A' to use a single molecule.",
            stacklevel=2,
        )
    return atoms


def write_pdb(path: str | Path, atoms: Atoms) -> None:
    """Write atoms as a PDB file, with a TER record between chains."""
    out, previous = [], None
    for i in range(len(atoms)):
        chain = str(atoms.chain[i])
        if previous is not None and chain != previous:
            out.append("TER")
        previous = chain
        name, element = str(atoms.name[i]), str(atoms.element[i])
        label = name if len(name) >= 4 or len(element) > 1 else f" {name}"
        x, y, z = atoms.xyz[i]
        out.append(
            f"{'HETATM' if atoms.hetero[i] else 'ATOM':<6}{(i + 1) % 100000:>5} {label:<4} {atoms.resname[i]:>3} "
            f"{chain}{atoms.resid[i]:>4}    {x:8.3f}{y:8.3f}{z:8.3f}{1:6.2f}{0:6.2f}          {element:>2}"
        )
    Path(path).write_text("\n".join([*out, "TER", "END"]) + "\n")


def superpose(mobile: Atoms, target: Atoms, first: int, last: int) -> tuple[Atoms, float, int]:
    """Move `mobile` onto `target` by least squares on the CA atoms both have in [first, last].

    Returns the moved atoms, the CA RMSD in angstrom and the number of CA pairs.
    """
    a, b = mobile.ca(), target.ca()
    common = [r for r in range(first, last + 1) if r in a and r in b]
    if len(common) < 3:
        raise ValueError(f"only {len(common)} shared CA atoms in residues {first}-{last}")
    P, Q = np.array([a[r] for r in common]), np.array([b[r] for r in common])
    cp, cq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - cp).T @ (Q - cq))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    shift = cq - R @ cp
    rmsd = float(np.sqrt((((P @ R.T + shift) - Q) ** 2).sum(1).mean()))
    return mobile.moved(R, shift), rmsd, len(common)
