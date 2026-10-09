# Phase 9 findings

## Model ladder

H=90, delivered repeat-purchase label, no-skill prevalence 0.720% on validation and 0.624% on test. Validation CIs use 1,000 customer bootstrap replicates. The test was evaluated once; its test CI is available for the selected model only.

| Model | Validation PR-AUC (95% CI) | Validation ROC-AUC | Validation lift@10% | Validation Brier | Test PR-AUC | Test ROC-AUC | Test lift@10% | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy prior | 0.00720 (0.00642–0.00801) | 0.500 | 1.12 | 0.00715 | 0.00624 | 0.500 | 0.96 | 0.00621 |
| Logistic | 0.01779 (0.01191–0.03243) | 0.586 | 2.11 | 0.23248 | 0.01288 | 0.569 | 1.99 | 0.19352 |
| Random forest | 0.00960 (0.00822–0.01551) | 0.572 | 1.45 | 0.04563 | 0.00948 | 0.555 | 1.94 | 0.04089 |
| LightGBM | 0.01685 (0.01037–0.02718) | 0.558 | 1.95 | 0.15855 | 0.01258 | 0.559 | 1.64 | 0.14386 |

The logistic model is the validation champion. Its validation PR-AUC paired-bootstrap difference versus the dummy baseline is positive (95% CI 0.00502–0.02514); the matching test interval is 0.00337–0.01432. The stored paired interval for LightGBM versus logistic was not produced correctly in the initial one-time test report, so the data do not support a valid boosting-versus-logistic paired verdict. Raw LightGBM and logistic test PR-AUC are close; do not claim boosting wins.

## Calibration and threshold

Cross-fitted sigmoid Brier was 0.007142; isotonic was 0.007139 and was selected. Improvement is negligible and based on 303 positive validation rows. Under the ASSUMPTIONS (20% margin, BRL 2 contact cost, 30% persuadable, train median order value BRL 84.99), validation threshold 0.50 has estimated total profit BRL 1.10. Contacting the top 10% gives -BRL 8,071.15 under the same assumptions. Sensitivity across cost and persuadable share is in `metrics/churn_validation.json`.

The one-time test run used the earlier sigmoid calibrator and its frozen no-contact threshold: TN 67,970, FP 0, FN 427, TP 0. The final saved model was subsequently rebuilt using validation only and isotonic calibration; test was not reopened. Treat the one-time test calibration and threshold outputs as historical-policy estimates, not final isotonic-policy estimates.

## Test population slices

| Slice | Customers | Positives | PR-AUC | Reliability |
|---|---:|---:|---:|---|
| Seen in train | 21,264 | 107 | 0.02205 | usable with caution |
| Unseen in train | 47,133 | 320 | 0.01315 | usable with caution |
| Single-order | 66,397 | 384 | 0.00705 | usable with caution |
| Multiple orders | 2,000 | 43 | 0.05269 | small subgroup |
| Value low | 22,799 | 140 | 0.00805 | usable with caution |
| Value middle | 22,799 | 131 | 0.01062 | usable with caution |
| Value high | 22,799 | 156 | 0.02016 | usable with caution |
| Top five states | 52,318 | 349 | 0.01279 | usable with caution |
| Other states | 16,079 | 78 | 0.01510 | usable with caution |

The single-order slice dominates population size and has PR-AUC only slightly above prevalence. Multiple-order PR-AUC is higher but represents just 2,000 customers. All slices have at least 30 positives; the smaller 43-positive multiple-order slice remains noisy.

## Robustness

| Validation setting | Logistic PR-AUC | ROC-AUC | Lift@10% |
|---|---:|---:|---:|
| H=90, both train snapshots | 0.01777 | 0.586 | 2.11 |
| H=120, both train snapshots | 0.01924 | 0.585 | 2.08 |
| H=90, later train snapshot only | 0.02304 | 0.581 | 1.98 |

The top-decile H=90/H=120 customer membership Jaccard is 0.681. The leading algorithm remains logistic and the lift is similar, so coarse prioritization is reasonably stable; exact individual membership is not. These are validation comparisons, not extra test evaluations.

## Drivers

Validation permutation importance reports the drop in PR-AUC after permuting a feature on a 5,000-row validation sample (two repeats). These are model reliance signals, not causal effects:

- Prior order frequency had the largest average PR-AUC drop (0.00373); purchase history carries the strongest ranking signal.
- Last purchase month reduced PR-AUC by 0.00283 when shuffled; calendar timing contributes useful context.
- Last order late and average review score each reduced PR-AUC by about 0.00233; delivery and customer experience help separate risk groups.
- Top category and preferred payment type each reduced PR-AUC by about 0.00228; shopping mix contributes additional ranking information.
- Freight share, average freight, last review score, and recency had smaller average drops of 0.00060–0.00134.

Figures: `docs/figures/churn_permutation_importance.png` and `docs/figures/churn_reliability.png`. SHAP summary and individual waterfall/force plots were skipped because SHAP is not installed; permutation importance is the available interpretation.

## Action matrix

The current score file has 93,104 customers. `service_recovery_flag` is true for 15,425 (16.6%) due to a last delivery delay or review score ≤2; check service recovery before marketing. Value tiers are current monetary terciles until Phase 10 CLV replaces them. Segment counts and assumption-based profit are listed below; all segments are negative under current economics, so the matrix text makes offers conditional on positive expected profit.

| Action segment | Customers | Share | Expected profit (BRL) |
|---|---:|---:|---:|
| high_high | 16,946 | 18.20% | -33,499 |
| high_mid | 15,836 | 17.01% | -31,299 |
| high_low | 16,898 | 18.15% | -33,399 |
| medium_high | 8,421 | 9.04% | -16,539 |
| medium_mid | 9,620 | 10.33% | -18,895 |
| medium_low | 9,308 | 10.00% | -18,282 |
| low_high | 5,668 | 6.09% | -10,889 |
| low_mid | 5,578 | 5.99% | -10,842 |
| low_low | 4,829 | 5.19% | -9,427 |

## Power analysis

The observed H=90 train base repeat rate is 0.9115%, not 3%. For 80% power and two-sided 5% alpha, approximate required sample sizes per arm are:

| MDE | Treatment rate | Customers per arm |
|---|---:|---:|
| Relative +20% | 1.094% | 46,883 |
| Relative +30% | 1.185% | 21,774 |
| Relative +50% | 1.367% | 8,512 |
| Relative +100% | 1.823% | 2,547 |
| Absolute +0.25 pp | 1.162% | 25,763 |
| Absolute +0.50 pp | 1.412% | 7,208 |
| Absolute +1.00 pp | 1.912% | 2,184 |

Olist's roughly 93,000 scored customers cannot reliably test a +20% effect with a balanced split and may not support the configured 15% holdout design. Larger effects are more feasible, but current scoring populations and eligibility filters reduce available sample size further.

## SIMULATED uplift results

These are SIMULATED validation-population outputs from 20 seeds per scenario; the 2018 test split was excluded from simulation. Scenario A assigns a 30% relative repeat lift only to customers with late last delivery and recency below the configured 90 days. Scenario B uses a 100% relative lift for the same eligible customers. A two-model LightGBM T-learner is noisy at these rare outcome rates. Uplift@10 is an in-simulation treated-minus-control rate estimate; expected profit uses the same ASSUMPTIONS and BRL 84.99 training median order value.

| SIMULATED scenario | Policy | Uplift@10 mean ± SD | Expected incremental profit BRL mean ± SD |
|---|---|---:|---:|
| A | Random | 0.000 ± 0.000 | -1,261.58 ± 0.14 |
| A | Highest propensity | 0.132 ± 0.394 | -1,261.77 ± 0.15 |
| A | Predicted uplift | 0.000 ± 0.000 | -1,261.25 ± 0.63 |
| A | Oracle true effect | 0.000 ± 0.000 | -1,257.66 ± 0.30 |
| B | Random | 0.000 ± 0.000 | -1,260.59 ± 0.36 |
| B | Highest propensity | 0.231 ± 0.385 | -1,261.07 ± 0.57 |
| B | Predicted uplift | 0.043 ± 0.194 | -1,258.48 ± 2.62 |
| B | Oracle true effect | 0.043 ± 0.193 | -1,247.33 ± 0.91 |

SIMULATED Qini coefficient mean ± SD was 0.00125 ± 0.00347 for scenario A and 0.00075 ± 0.00466 for scenario B. The noisy ordering and negative expected profit show that the learner does not establish who responds to an offer in real data. A real campaign would need the randomized test designed in docs/experiment_design.md.

## What this dataset can and cannot show

- It can show that prior behavior ranks repeat purchasers modestly better than the base rate on the chronological validation and one-time test splits.
- It can compare descriptive ranking by seen status, order count, value tier, and state, subject to small positive counts.
- It can estimate sample sizes under stated effect sizes and economic assumptions.
- It cannot show that an offer causes a repeat purchase, establish campaign ROI, or validate simulated uplift.
- It cannot robustly distinguish LightGBM from logistic with the paired interval currently recorded.
- It cannot support detailed personalization claims for the small multi-order subgroup or broad rollout without a real randomized experiment.
