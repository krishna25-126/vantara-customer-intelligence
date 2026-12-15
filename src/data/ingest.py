
"""M1 Ingestion: Load Online Retail II from the local Excel file.

The UCI Python API (ucimlrepo) does not serve dataset 502 ("Online Retail II")
even though the dataset exists on the UCI website. We therefore read the
Excel file directly (PRD Section 5.5, Option A fallback).

The workbook has two sheets: "Year 2009-2010" and "Year 2010-2011".
"""
from pathlib import Path

import pandas as pd

from src.utils.config import resolve
from src.utils.logger import get_logger

log = get_logger("ingest")

SHEETS = ["Year 2009-2010", "Year 2010-2011"]
CANDIDATES = ["online_retail_II.xlsx", "Online Retail II.xlsx",
              "online_retail_ii.xlsx", "Online_retail_II.xlsx"]


def _find_xlsx() -> Path:
    """Return the Excel file in data/raw/, trying known names first."""
    raw = resolve("data/raw")
    for name in CANDIDATES:
        p = raw / name
        if p.exists():
            return p
    for p in raw.glob("*.xlsx"):
        return p
    raise FileNotFoundError(
        f"No .xlsx file found in {raw}. Download online_retail_II.xlsx from "
        "https://archive.ics.uci.edu/dataset/502/online+retail+ii and extract it "
        "into data/raw/."
    )


def fetch_data():
    xlsx_path = _find_xlsx()
    log.info("Reading %s ...", xlsx_path)
    frames = []
    for sheet in SHEETS:
        try:
            part = pd.read_excel(xlsx_path, sheet_name=sheet)
            log.info("  sheet %-16s -> %d rows", sheet, len(part))
            frames.append(part)
        except ValueError:
            log.warning("  sheet %s not found, skipping", sheet)
    if not frames:
        log.warning("No named sheets matched; reading all sheets")
        all_sheets = pd.read_excel(xlsx_path, sheet_name=None)
        for name, part in all_sheets.items():
            log.info("  sheet %-16s -> %d rows", name, len(part))
            frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    log.info("Combined shape: %s", df.shape)
    log.info("Columns: %s", list(df.columns))
    return df


def run():
    df = fetch_data()

    # Cast mixed-type identifier/text columns to string before saving to Parquet.
    # Invoice   -> has 'C489449' cancellation codes
    # StockCode -> has 'POST', 'M', 'BANK CHARGES' etc.
    # Description -> occasionally numeric SKUs parsed as int by Excel
    for col in ("Invoice", "StockCode", "Description"):
        if col in df.columns:
            df[col] = df[col].astype(str)

    out_path = resolve("data/raw/online_retail_II.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    log.info("Saved -> %s", out_path)


if __name__ == "__main__":
    run()