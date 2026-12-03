"""Cutoff snapshots and targets. Definitions are fixed in PREREG.md."""
from __future__ import annotations

import pandas as pd

DEV_CUTOFFS = ["2010-06-01", "2010-09-01", "2010-12-01", "2011-03-01"]
HOLDOUT_CUTOFF = "2011-06-01"
CHURN_DAYS = 90
LTV_DAYS = 180


def history(tx: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Every row strictly before the cutoff. The only input features may see."""
    return tx[tx["invoice_date"] < pd.Timestamp(cutoff)]


def population(tx: pd.DataFrame, cutoff) -> pd.Index:
    """Customers with at least one non-cancelled purchase before the cutoff."""
    h = history(tx, cutoff)
    return pd.Index(sorted(h.loc[~h["is_cancel"], "customer_id"].unique()), name="customer_id")


def targets(tx: pd.DataFrame, cutoff, churn_days: int = CHURN_DAYS, ltv_days: int = LTV_DAYS) -> pd.DataFrame:
    c = pd.Timestamp(cutoff)
    pop = population(tx, c)
    d = tx["invoice_date"]

    w90 = tx[(d >= c) & (d < c + pd.Timedelta(days=churn_days)) & ~tx["is_cancel"]]
    active = pd.Series(pop.isin(w90["customer_id"].unique()).astype(int), index=pop, name="active90")

    w180 = tx[(d >= c) & (d < c + pd.Timedelta(days=ltv_days))]
    spend = (
        w180.groupby("customer_id")["revenue"].sum()
        .reindex(pop, fill_value=0.0).clip(lower=0.0).rename("spend180")
    )
    return pd.concat([active, spend], axis=1)
