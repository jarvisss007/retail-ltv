# Pre-registration — retail-ltv

**Frozen:** 2026-12-02, before any model has been fit or any target inspected.
Any change after this date is logged in the Amendments section at the bottom, with
the date, the reason, and whether results had been seen. Silent edits void the study.

## Question

On real transaction data, does a two-stage LightGBM model (P(return) × E(spend | return))
predict customer return and 6-month value better than the standard probabilistic
model (BG/NBD + Gamma-Gamma) and a simple RFM heuristic?

## Data

UCI Online Retail II (UK online retailer, 2009-12-01 to 2011-12-09).

Cleaning rules (fixed):
- Drop rows with no Customer ID.
- Drop non-product stock codes (postage, manual adjustments, fees, test codes; list in `src/retail_ltv/data.py`).
- Drop rows with price <= 0.
- Invoices starting with `C` are cancellations: kept as negative revenue and used for the cancel-rate feature.
- ~~Exact duplicate rows are dropped (the two Excel sheets overlap).~~ Replaced by amendment 1.

## Snapshots

A snapshot at cutoff date `c` includes every customer with at least one non-cancelled
purchase before `c`. Features use only rows dated before `c`.

| Role | Cutoffs |
|---|---|
| Development (tuning, model selection) | 2010-06-01, 2010-09-01, 2010-12-01, 2011-03-01 |
| **Holdout (run once, at the end)** | **2011-06-01** |

Model training for the holdout uses only snapshots whose target windows end before 2011-06-01.
The holdout cutoff leaves the full 180-day target window inside the data (ends 2011-11-28).

## Targets

- **Return (Stage 1):** `active90` = 1 if the customer makes at least one non-cancelled purchase in `[c, c+90d)`. Positive class = returns.
- **Value (Stage 2 / LTV):** `spend180` = net revenue (cancellations subtracted) in `[c, c+180d)`, floored at 0.
- **LTV prediction** = P(active90) × E(spend180 | spend180 > 0).

## Models

1. **RFM heuristic:** quintile scores on recency, frequency and monetary value, summed into one score. No fitting.
2. **BG/NBD + Gamma-Gamma** (`lifetimes`): return probability = 1 − P(0 purchases in 90 days | history); LTV = expected 180-day value.
3. **Two-stage LightGBM:** classifier for `active90`, regressor for `spend180` on returners. Imbalance handled with class weights; probabilities calibrated on development snapshots only.

## Metrics

Primary (these two decide the verdict):
1. **Churn:** PR-AUC on `active90`, LightGBM vs BG/NBD.
2. **LTV:** normalized Gini of predicted LTV against actual `spend180`, LightGBM vs BG/NBD + GG.

Secondary (reported, don't decide anything): Brier score and reliability curve, recall at
precision 0.5, top-decile lift, decile calibration of LTV, and HML bucket accuracy
(H = top 20%, M = next 30%, L = bottom 50% by actual vs predicted rank). Every comparison
against the RFM heuristic is reported too.

## Decision rule

On the **holdout cutoff only**, for each primary metric: 2,000 customer-level bootstrap
resamples (seed 20261202) of the difference LightGBM − BG/NBD.

- 95% CI lower bound > 0 → **supported**
- CI contains 0 → **not supported (tie)**
- 95% CI upper bound < 0 → **BG/NBD wins**

Two primary tests are run, so each verdict is stated alongside the other. Results are reported
either way, in the README, with the numbers.

## Amendments

**1. 2026-12-05: duplicate rows. No model results had been seen.**
The original rule dropped every exact duplicate row (34,335) on the reasoning that the two
sheets overlap. Checking showed that reason covers only part of them:
- 22,523 rows are the sheets' overlap (2010-12-01 to 2010-12-09), an exact copy of each other.
- 11,812 are repeated lines *within* a sheet, spread over 2009 to 2011. They can't be told apart
  from genuine repeat lines on an invoice.

New rule: keep the first sheet whole and only the second sheet's rows dated after it ends;
keep within-sheet repeats as real orders. Sensitivity check, reported alongside the main
result: rerun the holdout with all exact duplicates dropped and say whether the verdict changes.

**2. 2026-12-05: same-day cancelled orders. No rule change. No model results had been seen.**
Customer 12346 placed one order (74,215 units, £77,183) and cancelled all of it 16 minutes
later, so `active90` = 1 with `spend180` = 0. The rule is kept as written: a non-cancelled
purchase counts as a return. Added sensitivity check, reported alongside the main result:
count how often a window's only purchases were fully cancelled within 7 days, and rerun the
holdout with those customers marked inactive.
