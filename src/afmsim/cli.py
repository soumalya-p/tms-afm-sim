"""Command line: `tms-afm run` goes from PDB entries to result tables and figures."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import yaml

from . import __version__, figures, models, separability
from .imaging import Imaging
from .library import simulate_library


def load(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text())


def analyse(df: pd.DataFrame, system: dict, out: Path, splits: int = 20) -> None:
    """Write the result tables and figures for a table of simulated particles."""
    out.mkdir(parents=True, exist_ok=True)
    states = list(system["states"])
    df = df.assign(group=df["state"].map({s: v["group"] for s, v in system["states"].items()}))
    rows = []
    for question, label in [
        ("which of 6 states", "state"),
        ("which of 3 shapes", "group"),
        ("Act docked or free", "mode"),
    ]:
        rows.append({"question": question, **separability.accuracy(df, label)})
    summary = pd.DataFrame(rows).round(3)
    summary.to_csv(out / "accuracy.csv", index=False)
    conf = separability.confusion(df, "state", states)
    conf.round(3).to_csv(out / "confusion.csv")
    pair = separability.pairwise(df, states)
    pair.round(3).to_csv(out / "pairwise.csv")
    pw = separability.power(df, system["power"]["pairs"], system["power"]["particles"], splits=splits)
    pw.round(3).to_csv(out / "power.csv", index=False)
    figures.confusion(conf, summary, out / "confusion.png")
    figures.power(pw, out / "power.png")
    print(summary.to_string(index=False))
    print(f"results written to {out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="tms-afm", description=__doc__)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="the whole pipeline, starting from the PDB")
    run.add_argument("--imaging", required=True, help="imaging settings, e.g. config/air_calibrated.yaml")
    run.add_argument("--out", required=True, help="folder for results")
    run.add_argument("--work", default="work", help="folder for structures and conformers (1.7 GB in full)")
    run.add_argument("--quick", action="store_true", help="tiny library to check the installation; not for conclusions")
    run.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))

    ana = sub.add_parser("analyse", help="only the statistics, from an existing particles.csv.gz")
    ana.add_argument("particles")
    ana.add_argument("--out", required=True)

    fig = sub.add_parser("overview", help="figure of three models and their simulated images")
    fig.add_argument("--library", default="work/library")
    fig.add_argument("--imaging", nargs="+", required=True)
    fig.add_argument("--out", required=True, help="image file")

    for p in (run, ana):
        p.add_argument("--system", default="config/tms.yaml")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.command == "overview":
        chosen = {"Hcy-on (compact)": "HcyOn", "Act-on (intermediate)": "ActOn", "Cap-on (elongated)": "CapOn"}
        files = {title: Path(a.library) / f"{state}_docked_act0001.pdb" for title, state in chosen.items()}
        settings = {Path(p).stem.replace("_", " "): Imaging.from_dict(load(p)) for p in a.imaging}
        out.parent.mkdir(parents=True, exist_ok=True)
        figures.overview(files, settings, out)
        return
    system = load(a.system)

    if a.command == "analyse":
        analyse(pd.read_csv(a.particles), system, out)
        return

    im = Imaging.from_dict(load(a.imaging))
    n_conf, n_orient = system["library"]["conformers_per_mode"], system["library"]["orientations"]
    splits, library = 20, Path(a.work) / "library"
    if a.quick:
        n_conf, n_orient, splits, library = 5, 4, 2, Path(a.work) / "library_quick"
    pdb_dir = Path(a.work) / "pdb"
    models.fetch(system, pdb_dir)
    files = sorted(library.glob("*_act*.pdb"))
    if len(files) != 2 * n_conf * len(system["states"]):
        files = models.build_library(system, pdb_dir, library, n_conf)
    df = simulate_library(files, im, n_orient, a.workers)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "particles.csv.gz", index=False)
    print(f"{len(df)} simulated particles")
    analyse(df, system, out, splits)


if __name__ == "__main__":
    main()
