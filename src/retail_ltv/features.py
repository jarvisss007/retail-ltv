"""Customer features. Uses ONLY history before the cutoff; tests/test_leakage.py enforces this."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .snapshot import history, population

WINDOWS = (90, 180, 365)


def build_features(tx: pd.DataFrame, cutoff) -> pd.DataFrame:
    c = pd.Timestamp(cutoff)
    h = history(tx, c)
    pop = population(tx, c)
    buys = h[~h["is_cancel"]]

    inv = (
        buys.groupby(["customer_id", "invoice"])
        .agg(date=("invoice_date", "min"), value=("revenue", "sum"))
        .reset_index()
    )
    g = inv.groupby("customer_id")
    f = pd.DataFrame(index=pop)
    f["recency_days"] = (c - g["date"].max()).dt.days
    f["tenure_days"] = (c - g["date"].min()).dt.days
    f["frequency"] = g.size()
    f["monetary_total"] = g["value"].sum()
    f["avg_basket_value"] = g["value"].mean()
    f["max_basket_value"] = g["value"].max()

    gaps = inv.sort_values("date").groupby("customer_id")["date"].diff().dt.days
    f["mean_gap_days"] = gaps.groupby(inv["customer_id"]).mean()
    f["std_gap_days"] = gaps.groupby(inv["customer_id"]).std()

    for w in WINDOWS:
        recent = inv[inv["date"] >= c - pd.Timedelta(days=w)].groupby("customer_id")
        f[f"invoices_{w}d"] = recent.size()
        f[f"spend_{w}d"] = recent["value"].sum()

    f["n_products"] = buys.groupby("customer_id")["stock_code"].nunique()
    f["cancel_rate"] = h.groupby("customer_id")["is_cancel"].mean()
    f["is_uk"] = (h.groupby("customer_id")["country"].agg(lambda s: s.mode().iat[0]) == "United Kingdom").astype(int)

    count_cols = [col for col in f.columns if col.startswith(("invoices_", "spend_"))] + ["cancel_rate"]
    f[count_cols] = f[count_cols].fillna(0)
    return f.replace([np.inf, -np.inf], np.nan)
