"""Unit tests on synthetic data where the true answer is known."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uplift_targeting import data, evaluation, experiment, learners, policy  # noqa: E402
from uplift_targeting.config import ARMS, CONTROL  # noqa: E402

rng = np.random.default_rng(0)


def synthetic_rct(n=6000, effect_on_x0=0.3):
    """Randomised binary treatment whose effect exists only when x0 == 1."""
    X = rng.integers(0, 2, size=(n, 3)).astype(float)
    t = rng.integers(0, 2, n)
    p = 0.1 + effect_on_x0 * t * X[:, 0]
    y = (rng.random(n) < p).astype(float)
    return X, t, y


def test_qini_prefers_true_ranking():
    X, t, y = synthetic_rct()
    oracle = X[:, 0] + 1e-3 * rng.random(len(X))
    noise = rng.random(len(X))
    assert evaluation.qini_coefficient(oracle, t, y) > evaluation.qini_coefficient(noise, t, y) + 0.01


def test_uplift_at_k_recovers_effect():
    X, t, y = synthetic_rct(n=20000)
    score = X[:, 0] + 1e-3 * rng.random(len(X))
    assert evaluation.uplift_at_k(score, t, y, k=0.4) == pytest.approx(0.3, abs=0.04)


@pytest.mark.parametrize("cls", [learners.SLearner, learners.TLearner, learners.XLearner])
def test_meta_learners_find_heterogeneity(cls):
    X, t, y = synthetic_rct(n=20000)
    tau = cls().fit(X, t, y).predict(X)
    assert tau[X[:, 0] == 1].mean() > tau[X[:, 0] == 0].mean() + 0.15


def test_srm_flags_broken_split():
    good = pd.DataFrame({"segment": [CONTROL] * 1000 + [ARMS[0]] * 1000 + [ARMS[1]] * 1000})
    bad = pd.DataFrame({"segment": [CONTROL] * 1000 + [ARMS[0]] * 1150 + [ARMS[1]] * 1000})
    assert experiment.srm_test(good)["p_value"] > 0.5
    assert experiment.srm_test(bad)["p_value"] < 0.01


def test_choose_actions_respects_cost_and_budget():
    tau = {ARMS[0]: np.array([1.0, 0.1, 2.0, 0.0]), ARMS[1]: np.array([0.5, 0.2, 3.0, 0.0])}
    acts = policy.choose_actions(tau, margin=0.5, cost=0.2)
    assert list(acts) == [ARMS[0], CONTROL, ARMS[1], CONTROL]
    capped = policy.choose_actions(tau, margin=0.5, cost=0.2, budget=0.25)
    assert (capped != CONTROL).sum() == 1 and capped[2] == ARMS[1]


def test_aipw_is_unbiased_for_known_policy():
    n = 30000
    actions = np.array([CONTROL, *ARMS], dtype=object)
    logged = rng.choice(actions, n)
    true_spend = {CONTROL: 1.0, ARMS[0]: 2.0, ARMS[1]: 1.5}
    spend = np.array([true_spend[a] for a in logged]) + rng.normal(0, 1, n)
    mu = {a: np.zeros(n) for a in actions}  # deliberately wrong outcome model
    prop = {a: 1 / 3 for a in actions}
    pi = np.full(n, ARMS[0], dtype=object)
    value = policy.aipw_contributions(pi, logged, spend, mu, prop, margin=1.0, cost=0.0).mean()
    assert value == pytest.approx(2.0, abs=0.08)


def test_clean_fixes_typo_and_checks_integrity():
    raw = pd.DataFrame({
        "recency": [1], "history_segment": ["1) $0 - $100"], "history": [10.0], "mens": [1], "womens": [0],
        "zip_code": ["Surburban"], "newbie": [0], "channel": ["Web"], "segment": [CONTROL],
        "visit": [1], "conversion": [1], "spend": [30.0],
    })
    out = data.clean(raw)
    assert out.zip_code.iloc[0] == "Suburban"
    with pytest.raises(AssertionError):
        data.clean(raw.assign(conversion=0))
