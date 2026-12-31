"""The three figures: what the simulator does, the confusion matrix and the power curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .imaging import Imaging, scan, to_pixels
from .structure import read_structure

# module: (last residue, colour); boundaries fall inside the linkers
MODULES = {
    "Hcy": (353, "#d8c06c"),
    "Fol": (648, "#3c7848"),
    "Cap": (748, "#d8849c"),
    "Cob": (880, "#e41818"),
    "Act": (1185, "#002460"),
}
STATE_NAMES = {
    "HcyOn": "Hcy-on",
    "preHcyOn": "pre-Hcy-on",
    "ActOn": "Act-on",
    "FolOn": "Fol-on",
    "preFolOn": "pre-Fol-on",
    "CapOn": "Cap-on",
}
STYLE = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}


def _flat(xyz: np.ndarray) -> np.ndarray:
    """Turn a molecule so that its thinnest direction points up."""
    xyz = xyz - xyz.mean(0)
    _, axes = np.linalg.eigh(np.cov(xyz.T))
    axes = axes[:, ::-1]
    axes[:, 2] *= np.sign(np.linalg.det(axes))
    return xyz @ axes


def overview(models: dict[str, Path], imaging: dict[str, Imaging], path: Path) -> None:
    """One model per shape group (columns): the structure, then one simulated image per imaging setting (rows)."""
    half = 11.5
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1 + len(imaging), len(models), figsize=(6.4, 6.4), layout="constrained", squeeze=False)
        for col, (title, file) in enumerate(models.items()):
            atoms = read_structure(file, chains="AB")
            xyz = _flat(atoms.xyz / 10)
            ax, order = axs[0, col], np.argsort(xyz[:, 2])
            last = np.array([v[0] for v in MODULES.values()])
            colours = np.array([v[1] for v in MODULES.values()])[np.searchsorted(last, atoms.resid)]
            ax.scatter(xyz[order, 0], xyz[order, 1], s=2.5, c=colours[order], linewidths=0)
            ax.set_title(title)
            for row, im in enumerate(imaging.values(), 1):
                image = to_pixels(scan(xyz, atoms.radii_nm(), im), im, half_width_nm=half + 6)
                image = image + np.random.default_rng(col).normal(0, im.noise_nm, image.shape)
                e = image.shape[0] // 2 * im.pixel_nm
                shown = axs[row, col].imshow(image, cmap="afmhot", origin="lower", extent=(-e, e, -e, e))
                shown.set_clim(0, _row_max(im))
                if col == len(models) - 1:
                    fig.colorbar(shown, ax=axs[row, :].tolist(), label="height (nm)", shrink=0.8)
        for ax in axs.flat:
            ax.set(xlim=(-half, half), ylim=(-half, half), xticks=[], yticks=[], aspect="equal")
            ax.spines[:].set_visible(False)
        axs[0, 0].plot([-half + 1, -half + 11], [-half + 1] * 2, color="k", lw=2)
        axs[0, 0].text(-half + 6, -half + 1.8, "10 nm", ha="center", va="bottom", fontsize=8)
        for row, name in enumerate(["structure", *imaging]):
            axs[row, 0].text(-0.06, 0.5, name, transform=axs[row, 0].transAxes, rotation=90, ha="right", va="center")
        keys = [plt.Line2D([], [], marker="o", ls="", ms=5, color=c, label=m) for m, (_, c) in MODULES.items()]
        fig.legend(handles=keys, loc="outside lower center", ncols=5)
        fig.savefig(path)
        plt.close(fig)


def _row_max(im: Imaging) -> float:
    return 3.0 if im.drying_factor < 0.5 else 10.0


def confusion(table: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    names = [STATE_NAMES.get(s, s) for s in table.index]
    row = summary.iloc[0]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(4.4, 4.0), layout="constrained")
        shown = ax.imshow(table, cmap="Blues", vmin=0, vmax=max(0.5, float(table.to_numpy().max())))
        for (i, j), v in np.ndenumerate(table.to_numpy()):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="w" if v > 0.3 else "k")
        ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set(xlabel="predicted conformation", ylabel="true conformation")
        ax.set_title(f"{row['accuracy']:.0%} of particles assigned correctly (chance {row['chance']:.0%})", loc="left")
        fig.colorbar(shown, ax=ax, label="share of each true conformation", shrink=0.8)
        fig.savefig(path)
        plt.close(fig)


def power(table: pd.DataFrame, path: Path) -> None:
    looks = [("#0072B2", "o", "-"), ("#D55E00", "s", "--"), ("#009E73", "^", "-."), ("#6B6B6B", "D", ":")]
    mixes = sorted(table["switched"].unique(), reverse=True)
    with plt.rc_context(STYLE):
        fig, axs = plt.subplots(1, len(mixes), figsize=(6.4, 3.3), sharey=True, layout="constrained", squeeze=False)
        for ax, mix in zip(axs[0], mixes, strict=True):
            part = table[table["switched"] == mix]
            for (colour, marker, ls), (pair, g) in zip(looks, part.groupby(["from", "to"], sort=False), strict=False):
                label = " to ".join(STATE_NAMES.get(s, s) for s in pair)
                ax.plot(g["n_per_condition"], g["power"], color=colour, marker=marker, ls=ls, ms=4, lw=1.4, label=label)
                ax.fill_between(g["n_per_condition"], g["low"], g["high"], color=colour, alpha=0.12, lw=0)
            ax.axhline(0.8, color="0.75", lw=0.8, zorder=0)
            ax.set_xscale("log")
            ticks = [50, 100, 200, 500, 1000]
            ax.set_xticks(ticks, [str(t) if t < 1000 else "1k" for t in ticks])
            ax.minorticks_off()
            ax.set_ylim(-0.03, 1.05)
            ax.set(xlabel="particles per condition")
            ax.set_title("all molecules switch" if mix == 1 else f"{mix:.0%} of molecules switch", loc="left")
        axs[0, 0].set_ylabel("chance of detecting the change")
        fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
        fig.savefig(path)
        plt.close(fig)
