# Phase 10 action matrix

Value tiers are terciles of 12-month CLV; risk bands come from the frozen Phase 9 model. Expected profit uses the configured assumptions: BRL 2 contact cost, 30% persuadable share, 20% margin, and the training-snapshot mean item AOV of BRL 138.45. Freight is excluded.

| Risk ? CLV tier | Customers | Share | Expected profit (BRL) | Suggested action |
|---|---:|---:|---:|---|
| high_high | 8,429 | 9.05% | -16,529.52 | Check service issues first; offer only if expected profit is positive. |
| high_low | 23,152 | 24.87% | -45,522.99 | Do not spend a high-cost offer; keep an opt-in reminder available. |
| high_mid | 16,329 | 17.54% | -32,055.90 | Consider a low-cost offer after checking contact eligibility. |
| low_high | 11,187 | 12.02% | -21,370.47 | Use relevant recommendations; offer only if expected profit is positive. |
| low_low | 2,294 | 2.46% | -4,384.03 | No proactive contact; keep routine service available. |
| low_mid | 4,771 | 5.12% | -9,159.98 | Use low-cost product discovery after a new purchase signal. |
| medium_high | 11,419 | 12.26% | -22,205.01 | Check service issues first; offer only if expected profit is positive. |
| medium_low | 5,589 | 6.00% | -10,878.10 | Use an inexpensive reminder only when contact is permitted. |
| medium_mid | 9,934 | 10.67% | -19,328.18 | Test a modest offer only when expected profit is positive. |

Every segment has negative expected profit under these assumptions. Preserve service recovery, and require positive expected profit and contact eligibility before promotional contact. The old monetary_total value tier is retained only as a runtime-warned fallback if CLV values are unavailable.
