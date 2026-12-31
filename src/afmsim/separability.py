"""Can the conformations be told apart from particle measurements, and how many particles would it take?"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .imaging import FEATURES


def informative(df: pd.DataFrame) -> list[str]:
    """Features that vary at all (the number of lobes is constant in coarse images)."""
    return [f for f in FEATURES if df[f].std() > 0]


def lda_fit(X: np.ndarray, y: np.ndarray):
    """Linear discriminant analysis: class means, inverse pooled covariance and class frequencies."""
    classes = np.unique(y)
    means = np.array([X[y == c].mean(0) for c in classes])
    S = sum(np.cov(X[y == c].T) * ((y == c).sum() - 1) for c in classes) / (len(y) - len(classes))
    S_inv = np.linalg.inv(np.atleast_2d(S) + 1e-6 * np.eye(X.shape[1]))
    return classes, means, S_inv, np.array([np.mean(y == c) for c in classes])


def lda_predict(model, X: np.ndarray) -> np.ndarray:
    classes, means, S_inv, prior = model
    score = X @ S_inv @ means.T - 0.5 * np.sum(means @ S_inv * means, 1) + np.log(prior)
    return classes[np.argmax(score, 1)]


def cross_validate(df: pd.DataFrame, label: str, k: int = 5, seed: int = 0) -> np.ndarray:
    """Predicted labels from k-fold cross-validation split by conformer.

    All orientations of a conformer stay in one fold. Splitting by particle would let the classifier see
    the same molecule in training and test, and inflate the score.
    """
    files = np.array(df["file"].unique(), dtype=object)
    np.random.default_rng(seed).shuffle(files)
    fold = df["file"].map({f: i % k for i, f in enumerate(files)}).to_numpy()
    X = df[informative(df)].to_numpy(float)
    y = df[label].to_numpy(object).astype(str)
    out = np.empty(len(y), dtype=object)
    for i in range(k):
        train, test = fold != i, fold == i
        m, s = X[train].mean(0), X[train].std(0) + 1e-9
        out[test] = lda_predict(lda_fit((X[train] - m) / s, y[train]), (X[test] - m) / s)
    return out


def accuracy(df: pd.DataFrame, label: str, n_boot: int = 1000) -> dict:
    """Cross-validated accuracy, with a 95 % interval from resampling conformers (not particles)."""
    right = pd.Series(cross_validate(df, label) == df[label].to_numpy(object)).groupby(df["file"].to_numpy())
    hits, totals = right.sum().to_numpy(), right.count().to_numpy()
    pick = np.random.default_rng(0).integers(0, len(hits), (n_boot, len(hits)))
    lo, hi = np.percentile(hits[pick].sum(1) / totals[pick].sum(1), [2.5, 97.5])
    return {"accuracy": hits.sum() / totals.sum(), "low": lo, "high": hi, "chance": 1 / df[label].nunique()}


def confusion(df: pd.DataFrame, label: str, order: list[str]) -> pd.DataFrame:
    """Share of each true class (rows) given each predicted label (columns)."""
    table = pd.crosstab(df[label].to_numpy(object), cross_validate(df, label), normalize="index")
    return table.reindex(index=order, columns=order, fill_value=0.0)


def pairwise(df: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """Two-state accuracy for every pair of states; 0.5 means they cannot be told apart."""
    out = pd.DataFrame(np.nan, index=order, columns=order)
    for i, a in enumerate(order):
        for b in order[i + 1 :]:
            sub = df[df["state"].isin([a, b])]
            out.loc[a, b] = out.loc[b, a] = np.mean(cross_validate(sub, "state") == sub["state"].to_numpy(object))
    return out


def power(df: pd.DataFrame, pairs, sizes, mixes=(1.0, 0.3), splits: int = 20, repeats: int = 50) -> pd.DataFrame:
    """How often an experiment would detect a change from state A to a mixture containing state B.

    A one-dimensional score is trained on half of the conformers. Pretend experiments then draw n particles
    per condition from the other half, and count how often a Mann-Whitney test gives p < 0.05.
    The answer depends on which half is used, so it is averaged over several random splits; `low` and `high`
    are the lowest and highest split. These are upper bounds: real data add variation between preparations,
    aggregates and scan artefacts.
    """
    rng = np.random.default_rng(0)
    F, rows = informative(df), []
    for a, b in pairs:
        sub = df[df["state"].isin([a, b])]
        X, state = sub[F].to_numpy(float), sub["state"].to_numpy(object).astype(str)
        files = np.array(sub["file"].unique(), dtype=object)
        found = {(mix, n): [] for mix in mixes for n in sizes}
        for _ in range(splits):
            rng.shuffle(files)
            train = sub["file"].isin(set(files[: len(files) // 2])).to_numpy()
            m, s = X[train].mean(0), X[train].std(0) + 1e-9
            _, means, S_inv, _ = lda_fit((X[train] - m) / s, state[train])
            score = (X[~train] - m) / s @ S_inv @ (means[1] - means[0])
            sa, sb = (score[state[~train] == x] for x in (a, b))
            for (mix, n), powers in found.items():
                k = int(round(mix * n))
                x = rng.choice(sa, (repeats, n))
                z = np.hstack([rng.choice(sb, (repeats, k)), rng.choice(sa, (repeats, n - k))])
                powers.append(np.mean(stats.mannwhitneyu(x, z, axis=1).pvalue < 0.05))
        for (mix, n), powers in found.items():
            row = {"from": a, "to": b, "switched": mix, "n_per_condition": n}
            rows.append({**row, "power": np.mean(powers), "low": min(powers), "high": max(powers)})
    return pd.DataFrame(rows)
