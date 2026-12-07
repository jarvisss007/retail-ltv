"""BG/NBD + Gamma-Gamma must only learn from history before the cutoff."""
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

pytest.importorskip("lifetimes")
from retail_ltv.baselines import bgnbd_gg  # noqa: E402

CUTOFF = "2010-06-01"


@pytest.fixture
def synth():
    """300 customers with random purchase rhythms and dropout, spanning both sides of the cutoff."""
    rng = np.random.default_rng(0)
    rows = []
    for cust in range(300):
        rate = rng.gamma(2.0, 1 / 30)          # purchases per day
        drop = rng.beta(1.0, 4.0)              # chance of leaving after each purchase
        scale = rng.gamma(3.0, 15.0)           # this customer's typical order size
        day = rng.integers(0, 120)
        n = 0
        while day < 300:
            rows.append({"customer_id": cust, "invoice": f"{cust}-{n}", "quantity": 1,
                         "price": float(rng.gamma(6.0, scale / 6)),
                         "invoice_date": pd.Timestamp("2010-01-01") + pd.Timedelta(days=int(day)),
                         "is_cancel": False})
            n += 1
            if rng.random() < drop:
                break
            day += max(1, int(rng.exponential(1 / rate)))
    tx = pd.DataFrame(rows)
    tx["revenue"] = tx["quantity"] * tx["price"]
    return tx


def test_output_shape_and_range(synth):
    out = bgnbd_gg(synth, CUTOFF)
    assert out.notna().all().all()
    assert out["p_return90"].between(0, 1).all()
    assert (out["ltv180"] >= 0).all()


def test_future_rows_do_not_change_predictions(synth):
    base = bgnbd_gg(synth, CUTOFF)
    future = synth["invoice_date"] >= pd.Timestamp(CUTOFF)
    altered = synth.copy()
    altered.loc[future, "revenue"] *= 1000
    altered = altered[~future | (altered.index % 2 == 0)]   # also drop half the future rows
    pdt.assert_frame_equal(base, bgnbd_gg(altered, CUTOFF))
