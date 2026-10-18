"""Classical A/B-test readout: validity checks, effect estimates, power.

Everything here is about the *average* effect of each email versus no email.
Heterogeneity (who benefits) is handled in ``learners.py``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from .config import ARMS, CONTROL, OUTCOMES

COVARIATE_FORMULA = "recency + np.log1p(history) + mens + womens + newbie + C(zip_code) + C(channel)"


def srm_test(df: pd.DataFrame, expected_shares=None) -> dict:
    """Sample-ratio-mismatch chi-square test. A tiny p-value means broken randomisation."""
    counts = df["segment"].value_counts().reindex([CONTROL, *ARMS])
    k = len(counts)
    expected_shares = expected_shares or [1 / k] * k
    expected = np.array(expected_shares) * counts.sum()
    chi2, p = stats.chisquare(counts.values, expected)
    return {"counts": counts.to_dict(), "chi2": float(chi2), "p_value": float(p)}


def balance_table(df: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """Standardised mean differences of every covariate, each arm vs control.

    |SMD| < 0.1 is the usual rule of thumb for adequate balance.
    """
    rows = []
    ctrl = X[df["segment"].values == CONTROL]
    for arm in ARMS:
        trt = X[df["segment"].values == arm]
        pooled_sd = np.sqrt((trt.var() + ctrl.var()) / 2).replace(0, np.nan)
        smd = (trt.mean() - ctrl.mean()) / pooled_sd
        rows.append(smd.rename(arm))
    return pd.concat(rows, axis=1).rename_axis("covariate")


def _welch(y_t: np.ndarray, y_c: np.ndarray) -> tuple[float, float]:
    diff = y_t.mean() - y_c.mean()
    se = np.sqrt(y_t.var(ddof=1) / len(y_t) + y_c.var(ddof=1) / len(y_c))
    return float(diff), float(se)


def average_effects(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Unadjusted (Welch) and covariate-adjusted (ANCOVA / CUPED-style) effects.

    Regression adjustment with pre-period covariates keeps the estimate unbiased
    under randomisation but shrinks its variance; we report how much.
    """
    z = stats.norm.ppf(1 - alpha / 2)
    rows = []
    for arm in ARMS:
        sub = df[df["segment"].isin([CONTROL, arm])].copy()
        sub["treated"] = (sub["segment"] == arm).astype(int)
        for outcome in OUTCOMES:
            y_t = sub.loc[sub.treated == 1, outcome].to_numpy(float)
            y_c = sub.loc[sub.treated == 0, outcome].to_numpy(float)
            diff, se = _welch(y_t, y_c)
            fit = smf.ols(f"{outcome} ~ treated + {COVARIATE_FORMULA}", data=sub).fit(cov_type="HC1")
            adj, adj_se = float(fit.params["treated"]), float(fit.bse["treated"])
            rows.append({
                "arm": arm, "outcome": outcome,
                "control_mean": y_c.mean(), "treated_mean": y_t.mean(),
                "lift_abs": diff, "lift_rel": diff / y_c.mean(),
                "ci_low": diff - z * se, "ci_high": diff + z * se,
                "p_value": 2 * stats.norm.sf(abs(diff / se)),
                "adj_lift_abs": adj, "adj_ci_low": adj - z * adj_se, "adj_ci_high": adj + z * adj_se,
                "adj_p_value": float(fit.pvalues["treated"]),
                "variance_reduction": 1 - (adj_se / se) ** 2,
            })
    out = pd.DataFrame(rows)
    out["p_holm"] = multipletests(out["adj_p_value"], method="holm")[1]
    return out


def bootstrap_spend_ci(df: pd.DataFrame, arm: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for the spend lift (spend is zero-inflated and heavy-tailed)."""
    rng = np.random.default_rng(seed)
    y_t = df.loc[df.segment == arm, "spend"].to_numpy()
    y_c = df.loc[df.segment == CONTROL, "spend"].to_numpy()
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        diffs[b] = rng.choice(y_t, len(y_t)).mean() - rng.choice(y_c, len(y_c)).mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def minimum_detectable_effect(base_rate: float, n_per_arm: int, alpha=0.05, power=0.8) -> float:
    """Smallest absolute lift in a conversion rate detectable with the given design."""
    solver = NormalIndPower()
    h = solver.solve_power(nobs1=n_per_arm, alpha=alpha, power=power, ratio=1.0)
    # invert Cohen's h back to a proportion
    p1 = np.sin(np.arcsin(np.sqrt(base_rate)) + h / 2) ** 2
    return float(p1 - base_rate)


def required_sample_size(base_rate: float, lift_abs: float, alpha=0.05, power=0.8) -> int:
    h = proportion_effectsize(base_rate + lift_abs, base_rate)
    return int(np.ceil(NormalIndPower().solve_power(effect_size=h, alpha=alpha, power=power, ratio=1.0)))


def subgroup_effects(df: pd.DataFrame, outcome: str, by: str) -> pd.DataFrame:
    """Pre-specified subgroup lifts with a treatment x subgroup interaction test."""
    rows = []
    for arm in ARMS:
        sub = df[df["segment"].isin([CONTROL, arm])].copy()
        sub["treated"] = (sub["segment"] == arm).astype(int)
        inter = smf.ols(f"{outcome} ~ treated * C({by})", data=sub).fit(cov_type="HC1")
        joint = [p for p in inter.params.index if p.startswith("treated:")]
        p_inter = float(inter.f_test(" = 0, ".join(joint) + " = 0").pvalue) if joint else np.nan
        for level, g in sub.groupby(by):
            diff, se = _welch(g.loc[g.treated == 1, outcome].to_numpy(float),
                              g.loc[g.treated == 0, outcome].to_numpy(float))
            rows.append({"arm": arm, "subgroup": by, "level": level, "n": len(g),
                         "lift_abs": diff, "ci_low": diff - 1.96 * se, "ci_high": diff + 1.96 * se,
                         "p_interaction": p_inter})
    return pd.DataFrame(rows)
