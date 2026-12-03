"""Baselines the model must beat (PREREG.md). Weekend 1."""
from __future__ import annotations

import pandas as pd


def rfm_score(features: pd.DataFrame) -> pd.Series:
    """Quintile scores on recency (inverted), frequency and monetary value, summed. No fitting."""
    r = pd.qcut(-features["recency_days"].rank(method="first"), 5, labels=False) + 1
    fr = pd.qcut(features["frequency"].rank(method="first"), 5, labels=False) + 1
    m = pd.qcut(features["monetary_total"].rank(method="first"), 5, labels=False) + 1
    return (r + fr + m).rename("rfm_score")


def bgnbd_gg(tx: pd.DataFrame, cutoff):
    """BG/NBD + Gamma-Gamma via `lifetimes`: P(return in 90d) and expected 180d value."""
    raise NotImplementedError("Weekend 1: add `lifetimes` to requirements and fit here.")
