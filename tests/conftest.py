import pandas as pd
import pytest


def _row(cust, inv, date, qty, price, code="A1", country="United Kingdom"):
    return {"customer_id": cust, "invoice": inv, "stock_code": code, "quantity": qty,
            "price": price, "invoice_date": pd.Timestamp(date), "country": country,
            "is_cancel": inv.startswith("C"), "revenue": qty * price}


@pytest.fixture
def tx():
    rows = [
        _row(1, "100", "2010-01-05", 2, 10.0),
        _row(1, "101", "2010-03-01", 1, 30.0, code="B2"),
        _row(1, "102", "2010-06-10", 1, 50.0),           # after cutoff, inside 90d
        _row(2, "200", "2010-02-01", 5, 2.0, country="France"),
        _row(2, "C201", "2010-02-03", -1, 2.0),          # cancellation before cutoff
        _row(2, "202", "2010-10-15", 1, 99.0),           # after cutoff, outside 90d, inside 180d
        _row(3, "300", "2010-07-01", 1, 5.0),            # first purchase after cutoff: not in population
        _row(4, "400", "2010-05-30", 3, 4.0),
        _row(4, "C401", "2010-06-15", -3, 4.0),          # cancels after cutoff
    ]
    return pd.DataFrame(rows).sort_values("invoice_date").reset_index(drop=True)


CUTOFF = "2010-06-01"
