"""K-fold cross-fitting so every customer gets an out-of-fold CATE prediction.

With only ~580 purchasers in the whole experiment, a single 70/30 split leaves
too few buyers in the hold-out to tell policies apart. Cross-fitting uses all
64k customers for evaluation while every prediction stays out-of-sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from . import evaluation
from .config import ARMS, CONTROL, SEED


def folds(segment: pd.Series, k: int = 5, seed: int = SEED):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(segment)), segment))


def oof_cate(X: np.ndarray, segment: np.ndarray, y: np.ndarray, arm: str, learner_cls, fold_idx) -> np.ndarray:
    """Out-of-fold CATE of ``arm`` vs control for *every* customer (all arms)."""
    tau = np.zeros(len(y))
    for tr, te in fold_idx:
        m = np.isin(segment[tr], [CONTROL, arm])
        model = learner_cls().fit(X[tr][m], (segment[tr][m] == arm).astype(int), y[tr][m])
        tau[te] = model.predict(X[te])
    return tau


def nested_select_oof(X, segment, y, candidates, fold_idx, inner_val=0.25, seed=SEED):
    """Per outer fold: choose the learner with the best inner-validation Qini, refit, predict.

    Returns ({arm: oof tau}, list of chosen learner names per fold). Selection never
    sees the outer fold, so the policy evaluation below stays honest.
    """
    rng = np.random.default_rng(seed)
    tau = {arm: np.zeros(len(y)) for arm in ARMS}
    chosen = []
    for tr, te in fold_idx:
        perm = rng.permutation(tr)
        cut = int(len(perm) * (1 - inner_val))
        fit_i, val_i = perm[:cut], perm[cut:]
        scores = {}
        for L in candidates:
            q = []
            for arm in ARMS:
                mf = np.isin(segment[fit_i], [CONTROL, arm])
                mv = np.isin(segment[val_i], [CONTROL, arm])
                model = L().fit(X[fit_i][mf], (segment[fit_i][mf] == arm).astype(int), y[fit_i][mf])
                q.append(evaluation.qini_coefficient(model.predict(X[val_i][mv]),
                                                     (segment[val_i][mv] == arm).astype(int), y[val_i][mv]))
            scores[L.name] = float(np.mean(q))
        best = max(candidates, key=lambda L: scores[L.name])
        chosen.append({"chosen": best.name, **{f"val_qini::{k}": v for k, v in scores.items()}})
        for arm in ARMS:
            m = np.isin(segment[tr], [CONTROL, arm])
            model = best().fit(X[tr][m], (segment[tr][m] == arm).astype(int), y[tr][m])
            tau[arm][te] = model.predict(X[te])
    return tau, chosen


def oof_policy_tree(X, segment, spend, fold_idx, margin: float, cost: float,
                    max_depth: int = 2, min_samples_leaf: int = 3000) -> np.ndarray:
    """Out-of-fold actions from econml's doubly-robust policy tree.

    Instead of estimating effects and then thresholding, the tree searches
    directly for the shallow rule set that maximises estimated profit, which
    trades flexibility for much lower variance.
    """
    from econml.policy import DRPolicyTree
    from lightgbm import LGBMRegressor
    from sklearn.dummy import DummyClassifier

    from .learners import LGBM_PARAMS
    from .policy import ACTIONS

    actions = np.empty(len(spend), dtype=object)
    for tr, te in fold_idx:
        y = margin * spend[tr] - cost * (segment[tr] != CONTROL)
        tree = DRPolicyTree(
            max_depth=max_depth, min_samples_leaf=min_samples_leaf, honest=False,
            categories=list(ACTIONS), model_propensity=DummyClassifier(strategy="prior"),
            model_regression=LGBMRegressor(**LGBM_PARAMS), cv=3, random_state=SEED,
        )
        tree.fit(y, segment[tr], X=X[tr])
        actions[te] = np.array(ACTIONS, dtype=object)[tree.predict(X[te])]
    return actions


def oof_outcome_models(X, segment, spend, fold_idx, make_model):
    """Out-of-fold per-arm outcome predictions mu_a(x) for the AIPW estimator."""
    from .policy import ACTIONS

    mu = {a: np.zeros(len(spend)) for a in ACTIONS}
    for tr, te in fold_idx:
        for a in ACTIONS:
            m = segment[tr] == a
            mu[a][te] = make_model().fit(X[tr][m], spend[tr][m]).predict(X[te])
    return mu
