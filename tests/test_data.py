import pandas as pd

from retail_ltv.data import combine_sheets


def _sheet(dates, invoices):
    return pd.DataFrame({"Invoice": invoices, "InvoiceDate": pd.to_datetime(dates)})


def test_overlap_counted_once_and_within_sheet_repeats_kept():
    first = _sheet(["2010-11-30", "2010-12-05", "2010-12-05"], ["1", "2", "2"])  # repeat inside sheet
    second = _sheet(["2010-12-05", "2010-12-05", "2010-12-20"], ["2", "2", "3"])  # overlap copy + new
    out = combine_sheets(first, second)
    assert list(out["Invoice"]) == ["1", "2", "2", "3"]
