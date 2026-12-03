"""Features must not change when anything on or after the cutoff changes."""
import pandas as pd
import pandas.testing as pdt

from retail_ltv.features import build_features
from conftest import CUTOFF


def test_future_rows_do_not_change_features(tx):
    base = build_features(tx, CUTOFF)
    future = tx["invoice_date"] >= pd.Timestamp(CUTOFF)
    altered = tx.copy()
    altered.loc[future, "revenue"] *= 1000
    altered.loc[future, "quantity"] *= 1000
    extra = altered[future].assign(invoice="999", invoice_date=pd.Timestamp("2010-08-01"))
    altered = pd.concat([altered, extra], ignore_index=True)
    pdt.assert_frame_equal(base, build_features(altered, CUTOFF))


def test_dropping_future_rows_does_not_change_features(tx):
    past_only = tx[tx["invoice_date"] < pd.Timestamp(CUTOFF)]
    pdt.assert_frame_equal(build_features(tx, CUTOFF), build_features(past_only, CUTOFF))


def test_cutoff_day_is_excluded(tx):
    on_cutoff = pd.concat([tx, tx.iloc[[0]].assign(invoice="555", invoice_date=pd.Timestamp(CUTOFF))])
    pdt.assert_frame_equal(build_features(tx, CUTOFF), build_features(on_cutoff, CUTOFF))


def test_feature_values(tx):
    f = build_features(tx, CUTOFF)
    assert list(f.index) == [1, 2, 4]
    assert f.loc[1, "frequency"] == 2
    assert f.loc[1, "monetary_total"] == 50.0
    assert f.loc[1, "recency_days"] == (pd.Timestamp(CUTOFF) - pd.Timestamp("2010-03-01")).days
    assert f.loc[1, "n_products"] == 2
    assert f.loc[2, "cancel_rate"] == 0.5
    assert f.loc[2, "is_uk"] == 0
