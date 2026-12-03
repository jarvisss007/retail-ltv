# retail-ltv

A two-stage LightGBM customer model, churn (will they buy again in 90 days?) and
6-month value, tested against the textbook probabilistic model (BG/NBD + Gamma-Gamma)
and a plain RFM heuristic on real retail transactions.

The rules were frozen before any model ran: see [PREREG.md](PREREG.md).

**Status:** setup. No results yet.

## Verdict

_Pending. Reported here either way, with confidence intervals._

## Reproduce

```bash
bash scripts/download_data.sh        # UCI Online Retail II, ~45 MB
pip install -r requirements.txt
pytest
```

## Layout

| Path | What |
|---|---|
| `src/retail_ltv/data.py` | Load and clean the raw transactions |
| `src/retail_ltv/snapshot.py` | Cutoff snapshots and targets |
| `src/retail_ltv/features.py` | Customer features, computed only from history before the cutoff |
| `src/retail_ltv/baselines.py` | RFM heuristic, BG/NBD + Gamma-Gamma |
| `src/retail_ltv/model.py` | Two-stage LightGBM |
| `src/retail_ltv/evaluate.py` | Metrics and the bootstrap decision rule |
| `tests/` | Leakage and target tests, run in CI on every push |

## Limitations (known up front)

- About 5,900 customers from one UK online retailer over two years. That's small next to
  production retail; the method transfers, the specific numbers may not.
- Public data has no marketing, clickstream or in-store channel, so the feature set is
  transactional only.

## Data

Chen, D. (2012). Online Retail II. UCI Machine Learning Repository. CC BY 4.0.
