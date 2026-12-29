"""Recovery criteria against a common reference and donor-composition statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def criterion_passes(gain: np.ndarray, fraction: np.ndarray, gamma: float, rule: str) -> bool:
    """Per-budget criterion on valid replicates.

    rule "M": q2.5(gain) > 0 and median(fraction) >= gamma. The further condition of
    protocol 1.0.0, Pr(gain > 0) >= 0.8, is implied by q2.5(gain) > 0.
    rule "S": q2.5(gain) > 0 and q20(fraction) >= gamma, i.e. at least 80% of
    replicates reach gamma.
    """
    gain = np.asarray(gain, float)
    fraction = np.asarray(fraction, float)
    ok = np.isfinite(gain) & np.isfinite(fraction)
    gain, fraction = gain[ok], fraction[ok]
    if gain.size == 0:
        return False
    q025 = float(np.quantile(gain, 0.025))
    if rule == "M":
        return bool(q025 > 0 and np.median(fraction) >= gamma)
    if rule == "S":
        return bool(q025 > 0 and np.quantile(fraction, 0.20) >= gamma)
    raise ValueError(f"unknown rule {rule}")


def sustained_boundary(passes_by_budget: dict[int, bool]) -> int | None:
    """Earliest budget k such that the criterion holds at k and at every larger tested budget."""
    budgets = sorted(passes_by_budget)
    for i, k in enumerate(budgets):
        if all(passes_by_budget[j] for j in budgets[i:]):
            return int(k)
    return None


def type_coverage(subset_class_counts: dict[str, float], eval_weight_by_class: dict[str, float], min_cells: int = 5) -> float:
    """Target-evaluation weight of the classes that have >= min_cells labelled cells in the subset."""
    total = float(sum(eval_weight_by_class.values()))
    covered = sum(w for c, w in eval_weight_by_class.items() if subset_class_counts.get(c, 0) >= min_cells)
    return float(covered / total) if total > 0 else float("nan")


def _residual_ranks(y: np.ndarray, z: np.ndarray) -> np.ndarray:
    ry, rz = rankdata(y), rankdata(z)
    design = np.c_[np.ones_like(rz), rz]
    beta, *_ = np.linalg.lstsq(design, ry, rcond=None)
    return ry - design @ beta


def partial_spearman(y: np.ndarray, x: np.ndarray, z: np.ndarray, n_perm: int, rng: np.random.Generator) -> tuple[float, float]:
    """Spearman partial correlation of y and x given z, with a two-sided permutation p-value.

    Ranks of y and x are each residualised on the rank of z; the residuals are correlated.
    The p-value permutes the x residuals.
    """
    y, x, z = (np.asarray(v, float) for v in (y, x, z))
    ok = np.isfinite(y) & np.isfinite(x) & np.isfinite(z)
    y, x, z = y[ok], x[ok], z[ok]
    if y.size < 5 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan"), float("nan")
    ey, ex = _residual_ranks(y, z), _residual_ranks(x, z)
    ey = (ey - ey.mean()) / (ey.std() or 1.0)
    ex = (ex - ex.mean()) / (ex.std() or 1.0)
    rho = float(np.mean(ey * ex))
    perms = np.array([np.mean(ey * rng.permutation(ex)) for _ in range(n_perm)])
    p = float((1 + np.sum(np.abs(perms) >= abs(rho) - 1e-15)) / (n_perm + 1))
    return rho, p


def standardised_ols(y: np.ndarray, columns: dict[str, np.ndarray]) -> dict[str, float]:
    """OLS of y on z-scored predictors; returns coefficients (no inference)."""
    y = np.asarray(y, float)
    names = list(columns)
    X = np.column_stack([np.asarray(columns[n], float) for n in names])
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Xz = (X - X.mean(axis=0)) / sd
    beta, *_ = np.linalg.lstsq(np.c_[np.ones(len(y)), Xz], y, rcond=None)
    return {n: float(b) for n, b in zip(names, beta[1:])}


def matched_tertile_contrast(fraction: np.ndarray, n_cells: np.ndarray, coverage: np.ndarray) -> float:
    """Mean over n_cells tertiles of median(fraction | top-half coverage) - median(fraction | bottom half)."""
    df = pd.DataFrame({"f": fraction, "n": n_cells, "c": coverage}).dropna()
    if len(df) < 6:
        return float("nan")
    df["tert"] = pd.qcut(df.n.rank(method="first"), 3, labels=False)
    diffs = []
    for _, g in df.groupby("tert"):
        cut = g.c.median()
        hi, lo = g[g.c > cut].f, g[g.c <= cut].f
        if len(hi) and len(lo):
            diffs.append(float(hi.median() - lo.median()))
    return float(np.mean(diffs)) if diffs else float("nan")
