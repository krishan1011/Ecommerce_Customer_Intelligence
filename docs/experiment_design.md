# Phase 9 retention experiment design

## Objective and unit

The unit is `customer_unique_id`. The treatment is a retention offer sent to a customer; the control is a randomly selected 10–20% holdout that receives no offer. Assign customers once, before launch, and keep assignment stable across channels.

## Outcomes

The primary outcome is a delivered repeat purchase within the configured Phase 9 horizon `H`. Secondary outcomes are incremental item-price revenue and contribution margin per assigned customer; freight is excluded from revenue. Guardrails are unsubscribe and complaint rates. Analyze by intention to treat.

## Randomization and duration

Randomize eligible customers within predeclared value and risk strata, using a reproducible seed, with the control share from `params.yaml`. Run enrollment until the precomputed sample size is reached, then wait through the full `H`-day outcome window and delivery/status maturation. Do not stop early for a favorable lift. Stop enrollment for a material unsubscribe or complaint guardrail breach under a limit set by the campaign owner before launch.

## Analysis plan

Estimate the difference in repeat-purchase proportions with a two-sided two-proportion test at 5% alpha and report the absolute difference, relative difference, and confidence interval. Report incremental revenue and margin per assigned customer with customer-level bootstrap intervals. CUPED adjustment using pre-treatment history is optional and must be specified before outcomes are inspected. Report all randomized customers by arm, assignment failures, missing outcomes, and guardrails.

The Phase 9 uplift exercise is SIMULATED and does not establish campaign impact. A real campaign would need the randomized test designed in docs/experiment_design.md.
