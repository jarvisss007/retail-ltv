# retail-ltv

[![ci](https://github.com/jarvisss007/retail-ltv/actions/workflows/ci.yml/badge.svg)](https://github.com/jarvisss007/retail-ltv/actions/workflows/ci.yml)

A two-stage LightGBM customer model, churn (will they buy again in 90 days?) and
6-month value, tested against the textbook probabilistic model (BG/NBD + Gamma-Gamma)
and a plain RFM heuristic on real retail transactions.

The rules were frozen before any model ran: see [PREREG.md](PREREG.md).

**Status:** baselines and first LightGBM classifier built; spend model next. Final verdict not run yet.

## Verdict

_Pending. Reported here either way, with confidence intervals, from the holdout cutoff only._

## Progress so far (development data, not the verdict)

Churn ranking on one development cutoff (2010-12-01, 4,239 customers, 33% returned within 90 days).
PR-AUC, higher is better; a random ranking scores the return rate.

| Model | PR-AUC | Notes |
|---|---|---|
| Random / "nobody returns" | 0.33 | the floor |
| RFM heuristic | 0.63 | no fitting |
| LightGBM classifier (first try) | 0.68 | trained on the 2010-06 and 2010-09 snapshots only |
| BG/NBD | 0.69 | the opponent LightGBM must beat |

**Finding: BG/NBD is miscalibrated after Christmas.** At the 2010-06-01 cutoff it predicted a 51%
return rate against 50% actual. At 2010-12-01 it predicted 50% against 33%. It assumes a steady
purchase rhythm with no notion of season, which is the likely reason it over-predicts returns right after
the holiday rush (a hypothesis, to be checked on the other cutoffs).

**First LightGBM try: 0.68, a hair below BG/NBD.** It learned from two snapshots (about 6,000 rows),
neither of them after Christmas. Improvements are tried on development cutoffs only; the holdout is run once.

The calibration finding is a ranking-vs-calibration gap the LightGBM model can be tested against (Brier score, reliability curve).

## Reproduce

```bash
bash scripts/download_data.sh        # UCI Online Retail II, ~45 MB
pip install -r requirements.txt
pytest
```

`lifetimes` is unmaintained. If pip tries to change your pandas or numpy, install it on its own with
`pip install --no-deps lifetimes==0.11.3 autograd`.

## Layout

| Path | What |
|---|---|
| `src/retail_ltv/data.py` | Load and clean the raw transactions |
| `src/retail_ltv/snapshot.py` | Cutoff snapshots and targets |
| `src/retail_ltv/features.py` | Customer features, computed only from history before the cutoff |
| `src/retail_ltv/baselines.py` | RFM heuristic, BG/NBD + Gamma-Gamma |
| `src/retail_ltv/model.py` | Two-stage LightGBM |
| `src/retail_ltv/evaluate.py` | Metrics and the bootstrap decision rule |
| `tests/` | Leakage tests (features and BG/NBD never see past the cutoff), target and metric tests, run in CI on every push |

## Limitations (known up front)

- About 5,900 customers from one UK online retailer over two years. That's small next to
  production retail; the method transfers, the specific numbers may not.
- Public data has no marketing, clickstream or in-store channel, so the feature set is
  transactional only.

## Data

Chen, D. (2012). Online Retail II. UCI Machine Learning Repository. CC BY 4.0.
