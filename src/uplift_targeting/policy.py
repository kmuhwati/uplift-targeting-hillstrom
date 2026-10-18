"""Turn CATE estimates into a send/no-send/which-email decision and value it offline.

Policies are evaluated with a doubly-robust (AIPW) off-policy estimator. The
experiment logged each arm with a known probability, so the estimate is
unbiased for what the policy *would* have earned, and the outcome-model term
soaks up some of the variance of the very noisy spend variable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ARMS, CONTROL

ACTIONS = (CONTROL, *ARMS)


def profit(spend: np.ndarray, action: np.ndarray, margin: float, cost: float) -> np.ndarray:
    """Contribution of each customer under ``action``: margin x revenue - contact cost."""
    return margin * spend - cost * (action != CONTROL)


def choose_actions(tau: dict[str, np.ndarray], margin: float, cost: float, budget: float | None = None) -> np.ndarray:
    """Pick the arm with the highest expected incremental profit; e-mail only if it is positive.

    ``tau[arm]`` is the predicted incremental spend of ``arm`` versus no e-mail.
    With a ``budget`` (fraction of customers that may be e-mailed), only the top
    customers by expected incremental profit are contacted.
    """
    gains = np.column_stack([np.zeros_like(tau[ARMS[0]])] + [margin * tau[a] - cost for a in ARMS])
    best = gains.argmax(axis=1)
    if budget is not None:
        best_gain = gains.max(axis=1)
        cutoff = np.quantile(best_gain, 1 - budget)
        best = np.where(best_gain >= cutoff, best, 0)
    return np.array(ACTIONS, dtype=object)[best]


def aipw_contributions(policy_actions, logged_actions, spend, mu: dict[str, np.ndarray],
                       propensity: dict[str, float], margin: float, cost: float) -> np.ndarray:
    """Per-customer doubly-robust value; the mean over customers is the policy value.

    ``mu[a]`` holds out-of-fold predicted spend under action ``a`` for every customer.
    """
    mu_pi = np.select([policy_actions == a for a in ACTIONS], [mu[a] for a in ACTIONS])
    mu_logged = np.select([logged_actions == a for a in ACTIONS], [mu[a] for a in ACTIONS])
    p = np.array([propensity[a] for a in logged_actions])
    match = (policy_actions == logged_actions).astype(float)
    direct = margin * mu_pi - cost * (policy_actions != CONTROL)
    residual = profit(spend, logged_actions, margin, cost) - (margin * mu_logged - cost * (logged_actions != CONTROL))
    return direct + match / p * residual


def evaluate_policies(policies: dict[str, np.ndarray], logged, spend, mu, propensity, margin, cost,
                      reference: str, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Policy value per 1,000 customers, plus a *paired* bootstrap CI versus ``reference``.

    Pairing matters: two policies that agree on most customers have highly
    correlated values, so their difference is far more precise than either level.
    """
    rng = np.random.default_rng(seed)
    contrib = {k: aipw_contributions(v, logged, spend, mu, propensity, margin, cost) for k, v in policies.items()}
    nobody = aipw_contributions(np.full(len(spend), CONTROL, dtype=object), logged, spend, mu, propensity, margin, cost)
    n = len(spend)
    idx = [rng.integers(0, n, n) for _ in range(n_boot)]
    rows = []
    for name, c in contrib.items():
        d_ref = c - contrib[reference]
        d_none = c - nobody
        b_ref = np.array([d_ref[i].mean() for i in idx])
        b_none = np.array([d_none[i].mean() for i in idx])
        rows.append({
            "policy": name,
            "share_emailed": float((policies[name] != CONTROL).mean()),
            "vs_nobody_per_1k": 1000 * d_none.mean(),
            "vs_nobody_lo": 1000 * np.percentile(b_none, 2.5),
            "vs_nobody_hi": 1000 * np.percentile(b_none, 97.5),
            f"vs_reference_per_1k": 1000 * d_ref.mean(),
            "vs_reference_lo": 1000 * np.percentile(b_ref, 2.5),
            "vs_reference_hi": 1000 * np.percentile(b_ref, 97.5),
            "p_better_than_reference": float((b_ref > 0).mean()),
        })
    return pd.DataFrame(rows)
