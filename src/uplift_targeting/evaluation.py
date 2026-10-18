"""Uplift evaluation on a randomised hold-out set.

Individual treatment effects are never observed, so models are judged by how
well their *ranking* separates customers who respond to treatment. The Qini
curve does this by comparing treated and control outcomes among the top-k
customers by predicted uplift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def qini_curve(score: np.ndarray, t: np.ndarray, y: np.ndarray, n_points: int = 101):
    """Return (fraction_targeted, qini) where qini(k) is incremental outcome in the top k.

    qini(k) = Y_t(k) - Y_c(k) * N_t(k) / N_c(k), i.e. treated outcomes minus control
    outcomes rescaled to the treated group size.
    """
    order = np.argsort(-score, kind="stable")
    t, y = t[order], y[order]
    n_t, n_c = np.cumsum(t), np.cumsum(1 - t)
    y_t, y_c = np.cumsum(y * t), np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(n_c > 0, y_t - y_c * n_t / n_c, 0.0)
    q = np.concatenate([[0.0], q])
    frac = np.arange(len(q)) / (len(q) - 1)
    idx = np.linspace(0, len(q) - 1, n_points).round().astype(int)
    return frac[idx], q[idx]


def qini_coefficient(score, t, y) -> float:
    """Area between the model's Qini curve and the random-targeting line, per customer."""
    frac, q = qini_curve(score, t, y, n_points=len(score) + 1 if len(score) < 2000 else 2001)
    random_line = frac * q[-1]
    return float(np.trapezoid(q - random_line, frac) / len(score))


def uplift_at_k(score, t, y, k: float = 0.3) -> float:
    """Observed treated-minus-control mean outcome among the top k fraction."""
    top = np.argsort(-score, kind="stable")[: int(len(score) * k)]
    tt, yy = t[top], y[top]
    if tt.sum() == 0 or (1 - tt).sum() == 0:
        return float("nan")
    return float(yy[tt == 1].mean() - yy[tt == 0].mean())


def uplift_by_decile(score, t, y, n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"score": score, "t": t, "y": y})
    df["decile"] = pd.qcut(df["score"].rank(method="first", ascending=False), n_bins, labels=False) + 1
    g = df.groupby("decile")
    out = pd.DataFrame({
        "predicted": g["score"].mean(),
        "observed": g.apply(lambda d: d.loc[d.t == 1, "y"].mean() - d.loc[d.t == 0, "y"].mean(), include_groups=False),
        "n": g.size(),
    })
    return out.reset_index()


def bootstrap_metrics(score, t, y, n_boot: int = 200, seed: int = 0, k: float = 0.3) -> dict:
    """Point estimates plus 95% percentile bootstrap intervals over the hold-out set."""
    rng = np.random.default_rng(seed)
    n = len(score)
    qs, us = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        qs[b] = qini_coefficient(score[i], t[i], y[i])
        us[b] = uplift_at_k(score[i], t[i], y[i], k)
    return {
        "qini": qini_coefficient(score, t, y),
        "qini_lo": float(np.nanpercentile(qs, 2.5)), "qini_hi": float(np.nanpercentile(qs, 97.5)),
        f"uplift_top{int(k*100)}": uplift_at_k(score, t, y, k),
        f"uplift_top{int(k*100)}_lo": float(np.nanpercentile(us, 2.5)),
        f"uplift_top{int(k*100)}_hi": float(np.nanpercentile(us, 97.5)),
    }
