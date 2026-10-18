"""End-to-end pipeline: A/B readout -> uplift model comparison -> targeting policy.

Run from the project root:  python scripts/run_pipeline.py
Outputs land in reports/ (figures, CSV tables, metrics.json, RESULTS.md).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import shap  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402

from uplift_targeting import crossfit, data, evaluation, experiment, learners, plotstyle, policy  # noqa: E402
from uplift_targeting.config import ARMS, CONTROL, ECON, FIGURES, REPORTS, SEED, TABLES  # noqa: E402

plotstyle.apply()
FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
ARM_COLOR = {"Mens E-Mail": plotstyle.SERIES[0], "Womens E-Mail": plotstyle.SERIES[1]}
metrics: dict = {}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- 1. A/B readout
log("loading data")
df = data.load()
X_all = data.encode_features(df)
metrics["n_customers"] = len(df)

srm = experiment.srm_test(df)
balance = experiment.balance_table(df, X_all)
balance.to_csv(TABLES / "balance_smd.csv")
metrics["srm"] = srm
metrics["max_abs_smd"] = float(balance.abs().max().max())
log(f"SRM p={srm['p_value']:.3f}, max |SMD|={metrics['max_abs_smd']:.3f}")

effects = experiment.average_effects(df)
for arm in ARMS:
    lo, hi = experiment.bootstrap_spend_ci(df, arm)
    effects.loc[(effects.arm == arm) & (effects.outcome == "spend"), ["boot_ci_low", "boot_ci_high"]] = [lo, hi]
effects.to_csv(TABLES / "average_effects.csv", index=False)
metrics["average_effects"] = effects.round(6).to_dict(orient="records")

n_arm = int(df.segment.value_counts().min())
conv_base = float(df.loc[df.segment == CONTROL, "conversion"].mean())
metrics["power"] = {
    "n_per_arm": n_arm,
    "conversion_base_rate": conv_base,
    "mde_conversion_abs": experiment.minimum_detectable_effect(conv_base, n_arm),
    "n_needed_for_0.1pp_conversion_lift": experiment.required_sample_size(conv_base, 0.001),
}

subgroups = pd.concat([experiment.subgroup_effects(df, "visit", by)
                       for by in ("womens", "mens", "newbie", "channel", "zip_code", "history_segment")])
subgroups.to_csv(TABLES / "subgroup_visit_effects.csv", index=False)

# Figure: average effects (relative lift with CI) per outcome
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
for ax, outcome in zip(axes, ("visit", "conversion", "spend")):
    sub = effects[effects.outcome == outcome].reset_index(drop=True)
    for i, r in sub.iterrows():
        rel = lambda v: 100 * v / r.control_mean  # noqa: E731
        ax.errorbar(rel(r.adj_lift_abs), i, xerr=[[rel(r.adj_lift_abs - r.adj_ci_low)], [rel(r.adj_ci_high - r.adj_lift_abs)]],
                    fmt="o", color=ARM_COLOR[r.arm], ms=7, capsize=0, lw=2)
        ax.annotate(f"+{rel(r.adj_lift_abs):.0f}%", (rel(r.adj_lift_abs), i), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=9, color=plotstyle.INK_2)
    ax.axvline(0, color=plotstyle.AXIS, lw=1)
    ax.set_title(outcome.capitalize())
    ax.set_xlabel("Lift vs no e-mail (%)")
    ax.set_yticks(range(len(sub)), sub.arm)
    ax.set_ylim(-0.7, len(sub) - 0.3)
fig.suptitle("Both e-mails lift every outcome; the men's e-mail wins on all three", x=0.01, ha="left",
             fontsize=13, fontweight="bold")
fig.tight_layout()
plotstyle.save(fig, FIGURES / "01_average_effects.png")

# Figure: subgroup heterogeneity for the women's e-mail on visits
sg = subgroups[(subgroups.arm == "Womens E-Mail") & subgroups.subgroup.isin(["womens", "mens", "newbie", "channel"])].copy()
sg["label"] = sg.subgroup + " = " + sg.level.astype(str)
fig, ax = plt.subplots(figsize=(7, 4))
for i, (_, r) in enumerate(sg.iterrows()):
    ax.errorbar(100 * r.lift_abs, i, xerr=[[100 * (r.lift_abs - r.ci_low)], [100 * (r.ci_high - r.lift_abs)]],
                fmt="o", color=ARM_COLOR["Womens E-Mail"], ms=6, lw=2)
ax.set_yticks(range(len(sg)), sg.label)
ax.axvline(0, color=plotstyle.AXIS, lw=1)
ax.set_xlabel("Visit-rate lift (percentage points)")
ax.set_title("Women's e-mail: lift is concentrated in past women's-merchandise buyers")
plotstyle.save(fig, FIGURES / "02_subgroup_womens_visit.png")


# --------------------------------------------------------------------------- 2. Uplift models (5-fold cross-fitting)
log("cross-fitting uplift learners")
X = X_all.to_numpy()
seg_arr = df.segment.to_numpy()
fold_idx = crossfit.folds(df.segment, k=5)
metrics["crossfit_folds"] = 5

rows, curves, deciles, oof_store = [], {}, {}, {}
for arm in ARMS:
    m = np.isin(seg_arr, [CONTROL, arm])
    t = (seg_arr[m] == arm).astype(int)
    for outcome in ("visit", "spend"):
        y = df[outcome].to_numpy(float)
        for L in learners.ALL_LEARNERS:
            t0 = time.time()
            tau_oof = crossfit.oof_cate(X, seg_arr, y, arm, L, fold_idx)
            oof_store[(arm, outcome, L.name)] = tau_oof
            score = tau_oof[m]
            res = evaluation.bootstrap_metrics(score, t, y[m], n_boot=300, seed=SEED)
            res.update(arm=arm, outcome=outcome, learner=L.name, fit_seconds=round(time.time() - t0, 1))
            rows.append(res)
            curves[(arm, outcome, L.name)] = evaluation.qini_curve(score, t, y[m])
            deciles[(arm, outcome, L.name)] = evaluation.uplift_by_decile(score, t, y[m])
            log(f"{arm:14s} {outcome:6s} {L.name:26s} qini={res['qini']:.5f} [{res['qini_lo']:.5f}, {res['qini_hi']:.5f}]")

uplift = pd.DataFrame(rows)[["arm", "outcome", "learner", "qini", "qini_lo", "qini_hi",
                             "uplift_top30", "uplift_top30_lo", "uplift_top30_hi", "fit_seconds"]]
uplift.to_csv(TABLES / "uplift_model_comparison.csv", index=False)
metrics["uplift_models"] = uplift.round(6).to_dict(orient="records")

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for ax, (arm, outcome) in zip(axes.ravel(), [(a, o) for a in ARMS for o in ("visit", "spend")]):
    for j, L in enumerate(learners.ALL_LEARNERS):
        frac, q = curves[(arm, outcome, L.name)]
        style = dict(color=plotstyle.NEUTRAL, ls="--", lw=1.5) if L is learners.ResponseModel else dict(color=plotstyle.SERIES[j - 1])
        ax.plot(100 * frac, q, label=L.name, **style)
    ax.plot([0, 100], [0, q[-1]], color=plotstyle.AXIS, lw=1, ls=":", label="Random targeting")
    ax.set_title(f"{arm}: {outcome}")
    ax.set_xlabel("Customers targeted, ranked by predicted uplift (%)")
    ax.set_ylabel("Cumulative incremental " + ("visits" if outcome == "visit" else "spend ($)"))
axes[0, 0].legend(loc="lower right")
fig.suptitle("Qini curves (out-of-fold, 64k customers): area above the dotted line is the value of targeting",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout()
plotstyle.save(fig, FIGURES / "03_qini_curves.png")

# --------------------------------------------------------------------------- 3. Policy CATE with nested model selection
log("nested selection of the spend learner")
spend = df.spend.to_numpy(float)
candidates = (learners.SLearner, learners.TLearner, learners.XLearner, learners.CausalForest)
tau, chosen = crossfit.nested_select_oof(X, seg_arr, spend, candidates, fold_idx)
chosen = pd.DataFrame(chosen)
chosen.to_csv(TABLES / "nested_selection_per_fold.csv", index=False)
metrics["nested_selection"] = chosen["chosen"].value_counts().to_dict()
log(f"chosen per fold: {metrics['nested_selection']}")

# --------------------------------------------------------------------------- 4. Policy evaluation
log("evaluating targeting policies (AIPW)")
mu = crossfit.oof_outcome_models(X, seg_arr, spend, fold_idx,
                                 lambda: LGBMRegressor(**learners.LGBM_PARAMS))
propensity = df.segment.value_counts(normalize=True).to_dict()
resp_score = oof_store[("Mens E-Mail", "spend", learners.ResponseModel.name)]
rand_score = np.random.default_rng(SEED).random(len(df))
REFERENCE = "Men's e-mail to all"


def top_share(score, share, action):
    return np.where(score >= np.quantile(score, 1 - share), action, CONTROL).astype(object)


def build_policies(cost):
    n = len(df)
    return {
        "Email nobody": np.full(n, CONTROL, dtype=object),
        "Women's e-mail to all": np.full(n, "Womens E-Mail", dtype=object),
        REFERENCE: np.full(n, "Mens E-Mail", dtype=object),
        "Random 30% (men's)": top_share(rand_score, 0.3, "Mens E-Mail"),
        "Response model, top 30% (men's)": top_share(resp_score, 0.3, "Mens E-Mail"),
        "Uplift policy, top 30%": policy.choose_actions(tau, ECON.gross_margin, cost, budget=0.3),
        "Uplift policy, unconstrained": policy.choose_actions(tau, ECON.gross_margin, cost),
    }


log("cross-fitting a depth-2 doubly-robust policy tree")
tree_actions = crossfit.oof_policy_tree(X, seg_arr, spend, fold_idx, ECON.gross_margin, ECON.cost_per_email)
base_policies = {**build_policies(ECON.cost_per_email), "Policy tree, depth 2 (DR)": tree_actions}

pol = policy.evaluate_policies(base_policies, seg_arr, spend, mu, propensity,
                               ECON.gross_margin, ECON.cost_per_email, reference=REFERENCE, seed=SEED)
pol.to_csv(TABLES / "policy_values.csv", index=False)
mix = pd.Series(base_policies["Uplift policy, unconstrained"]).value_counts(normalize=True)

# How many customers would a confirmatory test need to detect a targeting gain?
gap = pol.set_index("policy").loc["Uplift policy, unconstrained"]
se_now = (gap.vs_reference_hi - gap.vs_reference_lo) / (2 * 1.96)
target_gain = 30.0  # $ per 1,000 customers
n_needed = int(len(df) * (se_now / (target_gain / 2.8)) ** 2)  # 2.8 = z(0.975) + z(0.8)
blanket = experiment.average_effects(df).query("arm == 'Mens E-Mail' and outcome == 'spend'").iloc[0]
breakeven_cost = ECON.gross_margin * blanket.adj_lift_abs
metrics["policy"] = {
    "margin": ECON.gross_margin, "cost_per_email": ECON.cost_per_email, "reference": REFERENCE,
    "unconstrained_action_mix": mix.round(4).to_dict(),
    "policy_tree_action_mix": pd.Series(tree_actions).value_counts(normalize=True).round(4).to_dict(),
    "breakeven_cost_mens_blanket": float(breakeven_cost),
    "paired_se_per_1k": float(se_now),
    "customers_needed_to_detect_30_per_1k_gain": n_needed,
    "values": pol.round(3).to_dict(orient="records"),
}
log("\n" + pol.to_string(index=False))
log(f"breakeven cost {breakeven_cost:.3f}; customers needed for $30/1k gain: {n_needed:,}")

budget_names = ["Random 30% (men's)", "Response model, top 30% (men's)", "Uplift policy, top 30%"]
b = pol.set_index("policy").loc[budget_names]

sweep = []
for c in ECON.cost_grid:
    p = policy.evaluate_policies(build_policies(c), seg_arr, spend, mu, propensity, ECON.gross_margin, c,
                                 reference=REFERENCE, n_boot=300, seed=SEED)
    p["cost_per_email"] = c
    sweep.append(p)
sweep = pd.concat(sweep)
sweep.to_csv(TABLES / "policy_cost_sweep.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
ax = axes[0]
show = [(REFERENCE, plotstyle.SERIES[0]), ("Response model, top 30% (men's)", plotstyle.NEUTRAL),
        ("Uplift policy, unconstrained", plotstyle.SERIES[2])]
for name, color in show:
    s = sweep[sweep.policy == name]
    ax.plot(s.cost_per_email, s.vs_nobody_per_1k, marker="o", color=color, label=name)
ax.axhline(0, color=plotstyle.AXIS, lw=1)
ax.axvline(ECON.cost_per_email, color=plotstyle.AXIS, lw=1, ls=":")
ax.set_xlabel("Cost per e-mail (USD, incl. fatigue)")
ax.set_ylabel("Profit vs e-mailing nobody, per 1,000 customers ($)")
ax.set_title("Profit of each policy as contact cost rises")
ax.legend(loc="lower left")
ax = axes[1]
s = sweep[sweep.policy == "Uplift policy, unconstrained"]
ax.plot(s.cost_per_email, s.vs_reference_per_1k, marker="o", color=plotstyle.SERIES[2])
ax.fill_between(s.cost_per_email, s.vs_reference_lo, s.vs_reference_hi, color=plotstyle.SERIES[2], alpha=0.15, lw=0)
ax.axhline(0, color=plotstyle.AXIS, lw=1)
ax.set_xlabel("Cost per e-mail (USD, incl. fatigue)")
ax.set_ylabel("Uplift policy minus blanket men's e-mail ($ / 1k)")
ax.set_title("Paired gain of uplift targeting over the blanket send (95% CI)")
plotstyle.save(fig, FIGURES / "04_policy_cost_sweep.png")

fig, ax = plt.subplots(figsize=(7.5, 3.2))
colors = [plotstyle.NEUTRAL, plotstyle.SERIES[1], plotstyle.SERIES[2]]
for i, (name, r) in enumerate(b.iterrows()):
    ax.barh(i, r.vs_nobody_per_1k, color=colors[i], height=0.55)
    ax.errorbar(r.vs_nobody_per_1k, i, xerr=[[r.vs_nobody_per_1k - r.vs_nobody_lo], [r.vs_nobody_hi - r.vs_nobody_per_1k]],
                color=plotstyle.INK_2, lw=1.2, capsize=3)
    ax.annotate(f"${r.vs_nobody_per_1k:,.0f}", (max(r.vs_nobody_hi, 0), i), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9, color=plotstyle.INK)
ax.set_yticks(range(len(b)), b.index)
ax.axvline(0, color=plotstyle.AXIS, lw=1)
ax.set_xlabel("Profit vs e-mailing nobody, per 1,000 customers ($), 95% CI")
ax.set_title("With a 30% send budget, who gets the e-mail matters")
plotstyle.save(fig, FIGURES / "07_budget_30pct.png")

# --------------------------------------------------------------------------- 5. What drives the effect?
log("explaining CATE")
surrogate = LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=15, random_state=SEED, verbose=-1)
surrogate.fit(X_all, tau["Womens E-Mail"])
sv = shap.TreeExplainer(surrogate).shap_values(X_all)
imp = pd.Series(np.abs(sv).mean(axis=0), index=X_all.columns).sort_values()
imp.to_csv(TABLES / "cate_drivers_womens.csv")
fig, ax = plt.subplots(figsize=(7, 4))
top = imp.tail(8)
ax.barh(top.index, top.values, color=plotstyle.SERIES[1], height=0.6)
ax.set_xlabel("Mean |SHAP| on predicted incremental spend ($)")
ax.set_title("What drives the women's e-mail effect (surrogate model)")
plotstyle.save(fig, FIGURES / "05_cate_drivers_womens.png")

seg_tbl = df.assign(tau_mens=tau["Mens E-Mail"], tau_womens=tau["Womens E-Mail"]).groupby(["mens", "womens"]).agg(
    n=("spend", "size"), tau_mens=("tau_mens", "mean"), tau_womens=("tau_womens", "mean"))
seg_tbl.to_csv(TABLES / "cate_by_purchase_history.csv")

best_visit = uplift[(uplift.arm == "Womens E-Mail") & (uplift.outcome == "visit") & (uplift.learner != learners.ResponseModel.name)] \
    .sort_values("qini", ascending=False).iloc[0].learner
dec = deciles[("Womens E-Mail", "visit", best_visit)]
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(dec.decile, 100 * dec.observed, color=plotstyle.SERIES[1], width=0.7, label="Observed lift")
ax.plot(dec.decile, 100 * dec.predicted, color=plotstyle.INK_2, marker="o", lw=1.5, label="Predicted lift")
ax.set_xticks(dec.decile)
ax.set_xlabel("Decile of predicted uplift (1 = highest)")
ax.set_ylabel("Visit-rate lift (pp)")
ax.set_title(f"Women's e-mail, {best_visit}: calibration by decile")
ax.legend()
plotstyle.save(fig, FIGURES / "06_uplift_by_decile.png")

# --------------------------------------------------------------------------- 6. Write results
(REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))


def md(frame: pd.DataFrame, floatfmt=".4f") -> str:
    return frame.to_markdown(index=False, floatfmt=floatfmt)


lines = [
    "# Results (auto-generated by scripts/run_pipeline.py)\n",
    f"Customers: {len(df):,} | SRM p-value {srm['p_value']:.3f} | max |SMD| {metrics['max_abs_smd']:.3f} | 5-fold cross-fitting\n",
    "## Average treatment effects (covariate-adjusted, Holm-corrected)\n",
    md(effects[["arm", "outcome", "control_mean", "treated_mean", "adj_lift_abs", "adj_ci_low", "adj_ci_high", "lift_rel", "p_holm", "variance_reduction"]]),
    f"\n## Power\n\n```json\n{json.dumps(metrics['power'], indent=2)}\n```\n",
    "\n## Uplift model comparison, out-of-fold (95% bootstrap CIs)\n",
    md(uplift, ".5f"),
    f"\n## Nested learner selection per outer fold\n\n{md(chosen, '.5f')}\n",
    f"\n## Policy values at margin {ECON.gross_margin:.0%}, ${ECON.cost_per_email:.2f}/e-mail (AIPW, per 1,000 customers)\n",
    md(pol, ".2f"),
    f"\nUnconstrained uplift policy action mix: {mix.round(3).to_dict()}\n",
    f"\nBreak-even contact cost for the blanket men's e-mail: ${breakeven_cost:.3f}  \n"
    f"Paired SE of (uplift policy - blanket) per 1k customers: ${se_now:.1f}  \n"
    f"Customers needed to detect a $30/1k targeting gain at 80% power: {n_needed:,}\n",
    "\n## Mean predicted incremental spend by purchase history\n",
    seg_tbl.reset_index().to_markdown(index=False, floatfmt=".3f"),
]
(REPORTS / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
log("done")
