"""Indian fiscal-year labels. FY runs April–March: FY26 = Apr 2025 – Mar 2026."""
import pandas as pd


def fy_label(d) -> str:
    d = pd.Timestamp(d)
    fy = d.year + 1 if d.month > 3 else d.year
    return f"FY{fy % 100:02d}"


def q_label(d) -> str:
    """Quarter ending Jun -> Q1, Sep -> Q2, Dec -> Q3, Mar -> Q4."""
    d = pd.Timestamp(d)
    q = ((d.month - 4) % 12) // 3 + 1
    return f"Q{q}{fy_label(d)}"
