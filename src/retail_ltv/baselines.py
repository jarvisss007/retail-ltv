"""Baselines the model must beat (PREREG.md). Weekend 1."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .snapshot import CHURN_DAYS, LTV_DAYS, history, population


def rfm_score(features: pd.DataFrame) -> pd.Series:
    """Quintile scores on recency (inverted), frequency and monetary value, summed. No fitting."""
    r = pd.qcut(-features["recency_days"].rank(method="first"), 5, labels=False) + 1
    fr = pd.qcut(features["frequency"].rank(method="first"), 5, labels=False) + 1
    m = pd.qcut(features["monetary_total"].rank(method="first"), 5, labels=False) + 1
    return (r + fr + m).rename("rfm_score")


def bgnbd_gg(tx: pd.DataFrame, cutoff, churn_days: int = CHURN_DAYS, ltv_days: int = LTV_DAYS,
             penalizer: float = 0.0) -> pd.DataFrame:
    """BG/NBD + Gamma-Gamma via `lifetimes`, fit only on history before the cutoff.

    Returns, per customer in the snapshot population:
    - p_return90: 1 - P(no purchase in the next `churn_days` | history)
    - ltv180: expected purchases in `ltv_days` x Gamma-Gamma expected order value
    Time unit is days. A purchase is one non-cancelled invoice.
    """
    from lifetimes import BetaGeoFitter, GammaGammaFitter
    from lifetimes.utils import summary_data_from_transaction_data

    c = pd.Timestamp(cutoff)
    pop = population(tx, c)
    h = history(tx, c)
    inv = (
        h[~h["is_cancel"]]
        .groupby(["customer_id", "invoice"], as_index=False)
        .agg(date=("invoice_date", "min"), value=("revenue", "sum"))
    )
    inv["date"] = inv["date"].dt.normalize()
    rfm = summary_data_from_transaction_data(
        inv, "customer_id", "date", monetary_value_col="value",
        observation_period_end=c, freq="D",
    ).reindex(pop)

    x, t_x, T = rfm["frequency"], rfm["recency"], rfm["T"]
    bgf = BetaGeoFitter(penalizer_coef=penalizer).fit(x, t_x, T)
    r, alpha = bgf.params_["r"], bgf.params_["alpha"]

    # Given alive, the purchase rate is Gamma(r + x, alpha + T); with no purchase there
    # is no dropout chance, so P(0 in t) = (1 - P_alive) + P_alive * P(0 in t | alive).
    p_alive = bgf.conditional_probability_alive(x, t_x, T)
    p_zero_if_alive = ((alpha + T) / (alpha + T + churn_days)) ** (r + x)
    p_return = p_alive * (1 - p_zero_if_alive)

    n_buys = bgf.conditional_expected_number_of_purchases_up_to_time(ltv_days, x, t_x, T)
    repeat = rfm[(x > 0) & (rfm["monetary_value"] > 0)]
    ggf = GammaGammaFitter(penalizer_coef=penalizer).fit(repeat["frequency"], repeat["monetary_value"])
    value = ggf.conditional_expected_average_profit(x, rfm["monetary_value"].clip(lower=0))

    return pd.DataFrame(
        {"p_return90": np.asarray(p_return), "ltv180": np.asarray(n_buys * value)}, index=pop
    )
