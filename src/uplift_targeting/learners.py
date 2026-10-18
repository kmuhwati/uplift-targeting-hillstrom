"""Conditional average treatment effect (CATE) learners for a single binary treatment.

All learners expose ``fit(X, t, y)`` and ``predict(X) -> tau_hat``. Treatment is
randomised with a known, constant propensity, which the DR/X-learners use
directly instead of estimating it.
"""
from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.dummy import DummyClassifier

from .config import SEED

# Uplift signals are small relative to outcome noise, so base learners are
# deliberately shallow and heavily regularised.
LGBM_PARAMS = dict(
    n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
    random_state=SEED, verbose=-1,
)


def _regressor():
    return LGBMRegressor(**LGBM_PARAMS)


def _is_binary(y) -> bool:
    return set(np.unique(y)) <= {0, 1}


def _outcome_model(y):
    return LGBMClassifier(**LGBM_PARAMS) if _is_binary(y) else LGBMRegressor(**LGBM_PARAMS)


def _predict_outcome(model, X):
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.predict(X)


class ResponseModel:
    """Baseline that models P(outcome | treated, x) and ignores the control group.

    This is what many teams ship as "targeting" and is the mistake uplift
    modelling exists to fix: it ranks customers who would buy anyway.
    """

    name = "Response model (baseline)"

    def fit(self, X, t, y):
        self.m = _outcome_model(y).fit(X[t == 1], y[t == 1])
        return self

    def predict(self, X):
        return _predict_outcome(self.m, X)


class SLearner:
    name = "S-learner"

    def fit(self, X, t, y):
        self.m = _outcome_model(y).fit(np.column_stack([X, t]), y)
        return self

    def predict(self, X):
        ones, zeros = np.ones(len(X)), np.zeros(len(X))
        return _predict_outcome(self.m, np.column_stack([X, ones])) - _predict_outcome(self.m, np.column_stack([X, zeros]))


class TLearner:
    name = "T-learner"

    def fit(self, X, t, y):
        self.m1 = _outcome_model(y).fit(X[t == 1], y[t == 1])
        self.m0 = _outcome_model(y).fit(X[t == 0], y[t == 0])
        return self

    def predict(self, X):
        return _predict_outcome(self.m1, X) - _predict_outcome(self.m0, X)


class XLearner:
    """Künzel et al. (2019). Imputes individual effects, then regresses them on x."""

    name = "X-learner"

    def fit(self, X, t, y):
        self.p = t.mean()
        t_model = TLearner().fit(X, t, y)
        d1 = y[t == 1] - _predict_outcome(t_model.m0, X[t == 1])
        d0 = _predict_outcome(t_model.m1, X[t == 0]) - y[t == 0]
        self.g1 = _regressor().fit(X[t == 1], d1)
        self.g0 = _regressor().fit(X[t == 0], d0)
        return self

    def predict(self, X):
        return self.p * self.g0.predict(X) + (1 - self.p) * self.g1.predict(X)


class DRLearner:
    """Doubly-robust learner (econml) with cross-fitting and a known propensity."""

    name = "DR-learner"

    def fit(self, X, t, y):
        from econml.dr import DRLearner as _DR

        self.m = _DR(
            model_propensity=DummyClassifier(strategy="prior"),
            model_regression=_regressor(),
            model_final=_regressor(),
            discrete_outcome=False, cv=3, random_state=SEED,
        )
        self.m.fit(y.astype(float), t, X=X)
        return self

    def predict(self, X):
        return self.m.effect(X)


class CausalForest:
    """Generalised random forest (Athey, Tibshirani & Wager) via econml's CausalForestDML."""

    name = "Causal forest"

    def fit(self, X, t, y):
        from econml.dml import CausalForestDML

        self.m = CausalForestDML(
            model_y=_regressor(), model_t=DummyClassifier(strategy="prior"),
            discrete_treatment=True, n_estimators=400, min_samples_leaf=200,
            max_samples=0.4, cv=3, random_state=SEED,
        )
        self.m.fit(y.astype(float), t, X=X)
        return self

    def predict(self, X):
        return self.m.effect(X)


ALL_LEARNERS = (ResponseModel, SLearner, TLearner, XLearner, DRLearner, CausalForest)
