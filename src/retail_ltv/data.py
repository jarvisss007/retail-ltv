"""Load and clean UCI Online Retail II. Cleaning rules are fixed in PREREG.md."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_PATH = Path(__file__).resolve().parents[2] / "data" / "online_retail_II.xlsx"
SHEETS = ["Year 2009-2010", "Year 2010-2011"]

# Non-product lines: postage, manual adjustments, fees, test codes.
NON_PRODUCT = {
    "POST", "DOT", "M", "D", "C2", "BANK CHARGES", "AMAZONFEE", "PADS", "CRUK",
    "S", "B", "ADJUST", "ADJUST2", "TEST001", "TEST002", "GIFT",
}

COLUMNS = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Description": "description",
    "Quantity": "quantity",
    "InvoiceDate": "invoice_date",
    "Price": "price",
    "Customer ID": "customer_id",
    "Country": "country",
}


def combine_sheets(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """Join the two yearly sheets without double-counting their overlap.

    The second sheet repeats every row of the first sheet's last days
    (2010-12-01 to 2010-12-09: 22,523 rows, an exact copy). Keep the first
    sheet whole and only the second sheet's rows dated after it ends.
    Repeated lines *within* a sheet are kept as real orders (PREREG amendment 1).
    """
    cutoff = first["InvoiceDate"].max()
    return pd.concat([first, second[second["InvoiceDate"] > cutoff]], ignore_index=True)


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    frames = pd.read_excel(path, sheet_name=SHEETS)
    return combine_sheets(frames[SHEETS[0]], frames[SHEETS[1]])


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.rename(columns=COLUMNS)[list(COLUMNS.values())].copy()
    df = df.dropna(subset=["customer_id"])
    df["customer_id"] = df["customer_id"].astype(int)
    df["invoice"] = df["invoice"].astype(str)
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df = df[~df["stock_code"].isin(NON_PRODUCT)]
    df = df[df["price"] > 0]
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["is_cancel"] = df["invoice"].str.startswith("C")
    df["revenue"] = df["quantity"] * df["price"]
    return df.sort_values("invoice_date").reset_index(drop=True)


def load_clean(path: Path = RAW_PATH) -> pd.DataFrame:
    return clean(load_raw(path))
