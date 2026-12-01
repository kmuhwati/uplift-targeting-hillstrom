# Who should get the e-mail? Uplift modelling and profit-based targeting on a 64,000-customer randomised experiment

![tests](https://img.shields.io/badge/tests-9%20passing-2a78d6) ![python](https://img.shields.io/badge/python-3.12-2a78d6) ![methods](https://img.shields.io/badge/methods-A%2FB%20testing%20%C2%B7%20CATE%20%C2%B7%20off--policy%20evaluation-1baf7a)

A retailer ran a three-arm randomised test: a men's merchandise e-mail, a women's merchandise e-mail, or no e-mail. This project reads out the test properly, asks whether a model can pick *which* customers to e-mail, and turns that into a send decision with a dollar value and a confidence interval.

**The short version:** the experiment is clean and both e-mails work. Uplift models find real, learnable heterogeneity in *who visits*, but at this sample size no targeting model beats "send the men's e-mail to everyone" on profit. Targeting starts paying off once contact costs rise past about $0.27 per e-mail. The recommendation is to ship the blanket send now, re-run the targeting question at higher contact costs, and use a confirmatory test about 17× larger before rolling out a model.

## Results at a glance

| Question | Answer | Evidence |
|---|---|---|
| Is the experiment valid? | Yes | Sample-ratio test p = 0.90; all covariates balanced (max \|SMD\| = 0.014) |
| Does the men's e-mail work? | Yes, strongly | Visits +7.6 pp (+72%), conversion +0.68 pp (+119%), spend +$0.77 per customer (+118%); Holm-adjusted p < 0.001 |
| Does the women's e-mail work? | Yes, but less | Visits +4.5 pp (+43%), spend +$0.43 per customer (+65%) |
| Who responds to the women's e-mail? | Past women's-merchandise buyers | Visit lift 7.3 pp vs 1.1 pp for non-buyers (interaction p = 3×10⁻²²) |
| Do uplift models beat a response model? | For the women's e-mail, yes | Out-of-fold Qini on visits: S-learner 0.0034 [0.0024, 0.0042] vs response model 0.0020 [0.0011, 0.0028] |
| Does targeting beat blanket sending on profit? | Not at $0.15 per e-mail | Best uplift policy is −$21 per 1,000 customers vs blanket men's e-mail, 95% CI [−$110, +$62] |
| When does targeting win? | When contact is expensive | At $0.60 per e-mail the uplift policy beats blanket sending by +$268 per 1,000 [+$171, +$366] |
| What would it take to prove a targeting gain? | ~1.07M customers | Needed to detect a $30 per 1,000 gain at 80% power, given the paired SE observed here |

![Average effects](reports/figures/01_average_effects.png)

## Business problem

Marketing wants to know three things:

1. Did the campaign work, and which creative worked better?
2. Can we save money by sending only to people the e-mail actually changes (the *persuadables*) instead of people who would buy anyway?
3. What is the profit-maximising rule for who gets which e-mail, or no e-mail at all?

Question 2 is where most "targeting" models go wrong. A model that predicts *who will buy if e-mailed* (a response model) ranks loyal customers first, and many of them would have bought anyway. What we need is the **conditional average treatment effect** (CATE): how much the e-mail *changes* each customer's behaviour.

## Data

[Kevin Hillstrom's MineThatData E-Mail Analytics Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html): 64,000 customers who bought in the past 12 months, randomised evenly into three arms. Outcomes are measured over the two weeks after the send: site visit, conversion and dollars spent. Pre-treatment covariates are recency, 12-month spend, past men's and women's purchases, new-customer flag, zip-code type and purchase channel.

Only 578 customers (0.9%) bought anything. That one fact drives most of the methodological choices below.

## Approach

```
1. A/B readout          SRM check -> covariate balance -> Welch + ANCOVA effects -> Holm correction
                        -> bootstrap CI for heavy-tailed spend -> power / MDE -> pre-specified subgroups
2. CATE estimation      6 learners x 2 arms x 2 outcomes, 5-fold cross-fitted (every prediction out-of-sample)
                        Response model | S-learner | T-learner | X-learner | DR-learner | Causal forest
3. Model evaluation     Qini coefficient + uplift@30% with 300-sample bootstrap CIs
4. Policy learning      Nested CV picks the spend learner per outer fold; choose argmax(margin x CATE - cost)
                        Also a depth-2 doubly-robust policy tree (econml) that optimises profit directly
5. Policy evaluation    Doubly-robust (AIPW) off-policy value, paired bootstrap vs the incumbent policy,
                        cost-sensitivity sweep, sample size needed for a confirmatory test
```

### Key design decisions

| Decision | Why | Alternative considered |
|---|---|---|
| **5-fold cross-fitting instead of a 70/30 split** | A 30% hold-out contains only ~170 buyers, so policy CIs were ±$150 per 1,000. Cross-fitting uses all 64k customers while keeping every prediction out-of-sample. | Single split (tried first; too noisy to support any conclusion) |
| **Nested model selection** | Picking the best learner on the same data used to value the policy inflates the result. Each outer fold chooses its learner on an inner validation split. | Choosing by best overall Qini (optimistic) |
| **AIPW policy value with *paired* comparisons** | Policies that agree on most customers have correlated values. Pairing against the incumbent shrinks the CI on the *difference*, which is the decision-relevant quantity. | Comparing each policy's level separately (CIs overlap uselessly) |
| **Known propensity (1/3)** | The experiment was randomised, so estimating propensities would only add noise. | Fitted propensity model |
| **Margin and contact cost as explicit, swept assumptions** | The data records revenue, not profit. The answer flips with contact cost, so the cost is shown as a curve, not a single number. | A single assumed cost |
| **Shallow, heavily regularised LightGBM base learners** | Treatment effects are small relative to outcome noise; deep trees fit noise. | Default hyper-parameters |

## Results

### 1. The experiment is valid and both e-mails work

Arm sizes are 21,387 / 21,307 / 21,306 (SRM χ² p = 0.90), and every covariate is balanced. Covariate adjustment (ANCOVA) cut variance by only about 3% for visits. Past behaviour predicts these short-window outcomes weakly, so CUPED-style adjustment buys little here, and the readout reports that rather than overselling it.

Spend is zero-inflated and heavy-tailed, so its CI is also bootstrapped. Men's e-mail spend lift: +$0.77 [+$0.48, +$1.05].

**Power:** with 21k customers per arm the minimum detectable conversion lift is 0.22 pp. Detecting a 0.1 pp lift would need about 97k per arm.

### 2. The women's e-mail effect is concentrated, the men's is not

![Subgroups](reports/figures/02_subgroup_womens_visit.png)

The women's e-mail lifts visits by 7.3 pp among past women's-merchandise buyers and only 1.1 pp among everyone else. The men's e-mail works roughly evenly across segments. The model-based CATE shows the same pattern: the predicted incremental spend from the men's e-mail is about 2× larger for customers who bought both categories ($1.44 vs $0.63 to $0.73).

### 3. Uplift learners vs a response model

![Qini curves](reports/figures/03_qini_curves.png)

| Arm / outcome | Best uplift learner (Qini, 95% CI) | Response model (Qini, 95% CI) | Verdict |
|---|---|---|---|
| Women's e-mail / visits | S-learner 0.0034 [0.0024, 0.0042] | 0.0020 [0.0011, 0.0028] | **Uplift models win** (all five beat the baseline) |
| Women's e-mail / spend | Causal forest 0.053 [0.019, 0.087] | 0.009 [−0.028, 0.049] | Only the causal forest is distinguishable from random |
| Men's e-mail / visits | Causal forest 0.0007 [−0.0004, 0.0016] | 0.0016 [0.0005, 0.0026] | **No learnable heterogeneity**; the response model wins |
| Men's e-mail / spend | T-learner 0.016 [−0.027, 0.056] | 0.018 [−0.025, 0.058] | Nothing beats random |

When the treatment effect is roughly proportional to baseline propensity, as with the men's e-mail, a response model is a strong ranking baseline. Uplift modelling earns its keep where the effect is concentrated in a segment that does not have the highest baseline propensity, as with the women's e-mail.

### 4. The targeting decision

At 35% gross margin and $0.15 per e-mail (send cost plus unsubscribe and fatigue cost), valued with AIPW over all 64k customers:

| Policy | Share e-mailed | Profit vs e-mailing nobody, per 1,000 | Difference vs blanket men's e-mail, per 1,000 [95% CI] |
|---|---|---|---|
| **Men's e-mail to all** | 100% | **+$116** [+$14, +$213] | (reference) |
| Uplift policy, unconstrained (nested CV) | 77% | +$95 | −$21 [−$110, +$62] |
| Response model, top 30% | 30% | +$62 | −$53 [−$130, +$26] |
| Policy tree, depth 2 (DR) | 89% | +$55 | −$61 [−$127, +$1] |
| Random 30% | 30% | +$45 | −$71 [−$154, +$10] |
| Women's e-mail to all | 100% | −$5 | −$121 [−$221, −$9] |

![Policy cost sweep](reports/figures/04_policy_cost_sweep.png)

The blanket men's e-mail breaks even at **$0.27 per contact**. Below that, sending to everyone is the best policy we can support with evidence. Above it, the uplift policy cuts sends and loses far less money: at $0.60 per contact it is +$268 per 1,000 better than blanket sending, and the CI excludes zero.

### 5. Recommendation

1. **Now:** send the men's e-mail to the full list. It is the only policy with a profit CI clear of zero.
2. **Do not deploy a targeting model yet.** Every model-based policy is statistically indistinguishable from, or worse than, the blanket send at current costs. Shipping one would add complexity with no demonstrated return.
3. **If contact costs rise** (SMS, paid channels, tighter fatigue limits), the cost sweep shows targeting becomes the right call. Re-run the pipeline with the new cost.
4. **To prove a targeting gain,** run a confirmatory test with about **1.07M customers**. That is the size needed to detect a $30 per 1,000 improvement at 80% power, given the paired standard error measured here.
5. **Creative insight:** the women's e-mail works for women's-merchandise buyers. A segment-specific creative test is cheaper than a targeting model and has a clearer hypothesis.

## Limitations

- **Revenue, not margin.** Gross margin (35%) and contact cost ($0.15) are assumptions. Both are in [`config.py`](src/uplift_targeting/config.py), and the cost sweep shows how the conclusion moves.
- **Two-week outcome window.** Long-run effects (unsubscribes, future purchases) are not observed and are only proxied through the fatigue component of contact cost.
- **2008 data, one campaign.** Effect sizes will not transfer directly. The *method* transfers: readout → CATE → nested selection → AIPW policy value with paired CIs.
- **Few buyers.** With 578 purchasers, spend-based CATE estimates are noisy by construction. The project reports this instead of tuning until something looks significant.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py      # ~4 MB, verifies row count and checksum
python scripts/run_pipeline.py       # ~20 min on a 6-core laptop CPU; writes everything in reports/
pytest -q                            # 9 tests on synthetic data with known answers
```

Every number in this README comes from [`reports/RESULTS.md`](reports/RESULTS.md) and [`reports/metrics.json`](reports/metrics.json), which the pipeline regenerates.

## Repository structure

```
src/uplift_targeting/
  config.py       paths, seed, business assumptions (margin, contact cost)
  data.py         load, validate (integrity assertions), encode
  experiment.py   SRM, balance, Welch + ANCOVA effects, Holm, bootstrap, power, subgroup tests
  learners.py     response model, S/T/X-learners, DR-learner and causal forest (econml)
  crossfit.py     out-of-fold CATE, nested learner selection, cross-fitted DR policy tree
  evaluation.py   Qini curve and coefficient, uplift@k, decile calibration, bootstrap
  policy.py       action selection, AIPW off-policy value, paired bootstrap vs a reference
scripts/          download_data.py, run_pipeline.py
tests/            unit tests on synthetic RCTs where the true effect is known
reports/          figures/, tables/, RESULTS.md, metrics.json
```

## References

- Radcliffe, N. (2007). *Using control groups to target on predicted lift.* (Qini curves)
- Künzel, S. et al. (2019). *Metalearners for estimating heterogeneous treatment effects.* PNAS.
- Athey, S., Tibshirani, J. & Wager, S. (2019). *Generalized random forests.* Annals of Statistics.
- Athey, S. & Wager, S. (2021). *Policy learning with observational data.* Econometrica.
- Deng, A. et al. (2013). *Improving the sensitivity of online controlled experiments by utilizing pre-experiment data* (CUPED).
- Data: Hillstrom, K. (2008). MineThatData E-Mail Analytics and Data Mining Challenge.

## Author

Built by [Kumbirai Muhwati](https://kmuhwati.github.io/). More projects, including two with live demos, are on the portfolio.
