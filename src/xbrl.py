"""Parse NSE/BSE financial-results XBRL (Ind AS) into the same line items the ratio code uses.

Handles both formats NSE publishes:
  • XBRL instance XML   (<in-capmkt:RevenueFromOperations contextRef=… unitRef=…>123</…>)
  • inline XBRL HTML    (<ix:nonFraction name="in-capmkt:RevenueFromOperations" scale="5" …>1,234.56</…>)

From first principles, an XBRL fact is   value + concept name + context + unit:
  - the *context* says which period (a duration start→end, or an instant date) and whether the number is
    for the whole company or a slice of it (a "dimension", e.g. one business segment);
  - the *unit* says INR, INR per share, or shares;
  - inline XBRL also has *scale* (value shown × 10^scale) and *sign*.
We keep whole-company facts only, convert money to ₹ crore (1 crore = 10^7), and classify each period as a
quarter (~91 days), a year (~365 days) or a balance-sheet date (instant).
"""
import re
from dataclasses import dataclass
from html import unescape
from pathlib import Path

import pandas as pd

CRORE = 1e7

# Our line item → candidate Ind AS taxonomy concept names (local names, first found wins).
CONCEPTS = {
    "Sales": ["RevenueFromOperations"],
    "Other Income": ["OtherIncome"],
    "Total Income": ["Income", "TotalIncome"],
    "Total Expenses": ["Expenses", "TotalExpenses"],
    "Raw Material Cost": ["CostOfMaterialsConsumed"],
    "Purchases": ["PurchasesOfStockInTrade"],
    "Change in Inventory": ["ChangesInInventoriesOfFinishedGoodsWorkInProgressAndStockInTrade"],
    "Employee Cost": ["EmployeeBenefitExpense", "EmployeeBenefitsExpense"],
    "Interest": ["FinanceCosts"],
    "Depreciation": ["DepreciationDepletionAndAmortisationExpense", "DepreciationAndAmortisationExpense",
                     "DepreciationAmortisationAndImpairmentExpense"],
    "Other Expenses": ["OtherExpenses"],
    "Exceptional items": ["ExceptionalItemsBeforeTax", "ExceptionalItems"],
    "Profit before tax": ["ProfitBeforeTax", "ProfitLossBeforeTax"],
    "Current tax": ["CurrentTax"],
    "Deferred tax": ["DeferredTax"],
    "Tax": ["TaxExpense", "TotalTaxExpense", "IncomeTaxExpense"],
    "Net profit": ["ProfitLossForPeriod", "ProfitLossForThePeriod", "ProfitLoss"],
    "Net profit to owners": ["ProfitOrLossAttributableToOwnersOfParent", "ProfitLossAttributableToOwnersOfParent"],
    "EPS basic (₹)": ["BasicEarningsLossPerShareFromContinuingAndDiscontinuedOperations",
                      "BasicEarningsLossPerShareFromContinuingOperations", "BasicEarningsPerShare"],
    "Paid-up capital": ["PaidUpValueOfEquityShareCapital"],
    "Face value (₹)": ["FaceValueOfEquityShareCapital"],
    # statement of assets and liabilities (half-yearly / annual)
    "Equity Share Capital": ["EquityShareCapital"],
    "Reserves": ["OtherEquity"],
    "Borrowings (non-current)": ["BorrowingsNoncurrent", "NoncurrentBorrowings"],
    "Borrowings (current)": ["BorrowingsCurrent", "CurrentBorrowings"],
    "Receivables": ["TradeReceivablesCurrent", "CurrentTradeReceivables", "TradeReceivables"],
    "Net Block": ["PropertyPlantAndEquipment"],
    "Capital Work in Progress": ["CapitalWorkInProgress"],
    "Cash & Bank": ["CashAndCashEquivalents"],
    "Total Assets": ["Assets"],
    # cash flow (half-yearly / annual)
    "Cash from Operating Activity": ["CashFlowsFromUsedInOperatingActivities", "NetCashFlowsFromUsedInOperatingActivities"],
    "Cash from Investing Activity": ["CashFlowsFromUsedInInvestingActivities", "NetCashFlowsFromUsedInInvestingActivities"],
    "Cash from Financing Activity": ["CashFlowsFromUsedInFinancingActivities", "NetCashFlowsFromUsedInFinancingActivities"],
}
NOT_MONEY = {"EPS basic (₹)", "Face value (₹)"}


@dataclass
class Fact:
    concept: str      # local name, e.g. RevenueFromOperations
    context: str
    unit: str
    value: float | None
    text: str


# ---------------- low-level parsing ----------------
_CTX_RE = re.compile(r"<(?:[\w-]+:)?context\b[^>]*\bid=\"([^\"]+)\"[^>]*>(.*?)</(?:[\w-]+:)?context>", re.S | re.I)
_UNIT_RE = re.compile(r"<(?:[\w-]+:)?unit\b[^>]*\bid=\"([^\"]+)\"[^>]*>(.*?)</(?:[\w-]+:)?unit>", re.S | re.I)
_IX_RE = re.compile(r"<ix:(nonFraction|nonNumeric)\b([^>]*)>(.*?)</ix:\1>", re.S | re.I)
_XML_FACT_RE = re.compile(r"<([\w-]+):([A-Za-z]\w*)\b([^>]*\bcontextRef=\"[^\"]+\"[^>]*)(?:/>|>(.*?)</\1:\2>)", re.S)


def _attr(attrs: str, name: str) -> str | None:
    m = re.search(rf"\b{name}=\"([^\"]*)\"", attrs, re.I)
    return m.group(1) if m else None


def _date(block: str, tag: str) -> str | None:
    m = re.search(rf"<(?:[\w-]+:)?{tag}>\s*([0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}})", block, re.I)
    return m.group(1) if m else None


def _plain(s: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


def _number(text: str, scale: str | None = None, sign: str | None = None) -> float | None:
    t = _plain(text).replace(",", "").replace(" ", "")
    neg = t.startswith("(") and t.endswith(")")
    t = t.strip("()")
    if t in ("", "-", "–", "NA", "nil", "Nil"):
        return 0.0 if t in ("-", "–", "nil", "Nil") else None
    try:
        v = float(t)
    except ValueError:
        return None
    if scale:
        v *= 10 ** int(scale)
    if neg or sign == "-":
        v = -v
    return v


def parse_file(path: Path) -> tuple[list[Fact], dict, dict]:
    """Return (facts, contexts, units). contexts[id] = {start, end, instant, dims}; units[id] = kind."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    contexts = {}
    for cid, block in _CTX_RE.findall(raw):
        contexts[cid] = {"start": _date(block, "startDate"), "end": _date(block, "endDate"),
                         "instant": _date(block, "instant"),
                         "dims": bool(re.search(r"explicitMember|typedMember", block, re.I))}
    units = {}
    for uid, block in _UNIT_RE.findall(raw):
        b = block.lower()
        units[uid] = ("per_share" if "divide" in b or "shares" in b and "inr" in b
                      else "shares" if "shares" in b else "money" if "inr" in b else "pure")
    facts = []
    if "<ix:" in raw.lower():
        for kind, attrs, inner in _IX_RE.findall(raw):
            name = (_attr(attrs, "name") or "").split(":")[-1]
            ctx = _attr(attrs, "contextRef") or ""
            val = _number(inner, _attr(attrs, "scale"), _attr(attrs, "sign")) if kind.lower() == "nonfraction" else None
            facts.append(Fact(name, ctx, _attr(attrs, "unitRef") or "", val, _plain(inner)[:200]))
    else:
        for prefix, name, attrs, inner in _XML_FACT_RE.findall(raw):
            if prefix.lower() in ("xbrli", "link", "xlink"):
                continue
            unit = _attr(attrs, "unitRef") or ""
            val = _number(inner or "") if unit else None
            facts.append(Fact(name, _attr(attrs, "contextRef") or "", unit, val, _plain(inner or "")[:200]))
    return facts, contexts, units


def report_basis(facts: list[Fact], path: Path) -> str:
    """'consolidated', 'standalone' or 'unknown' — from the filing's own 'nature of report' field, else the file name."""
    for f in facts:
        if re.search(r"StandaloneConsolidated|NatureOfReport|WhetherResultsAreConsolidated", f.concept, re.I):
            t = f.text.lower()
            if "standalone" in t or "non-consolidated" in t or t in ("no", "false"):
                return "standalone"
            if "consolidated" in t or t in ("yes", "true"):
                return "consolidated"
    n = path.name.lower()
    return "standalone" if "standalone" in n else "consolidated" if "consolidated" in n else "unknown"


def company_ids(facts: list[Fact]) -> dict:
    """The filing's own 'NSE Symbol' and 'Scrip Code' fields, if present."""
    ids = {}
    for f in facts:
        name = f.concept.lower()
        if "symbol" in name and "msei" not in name and f.text and "symbol" not in ids:
            ids["symbol"] = f.text.strip().upper()
        elif "scripcode" in name and f.text and "scrip" not in ids:
            ids["scrip"] = f.text.strip()
    return ids


def belongs_to(facts: list[Fact], symbol: str | None, scrip: str | None = None) -> bool | None:
    """True/False if the file names its company, None if it doesn't say (only the ids we know are compared)."""
    ids = company_ids(facts)
    checks = []
    if symbol and "symbol" in ids:
        checks.append(ids["symbol"] == symbol.upper())
    if scrip and "scrip" in ids:
        checks.append(ids["scrip"] == str(scrip))
    return any(checks) if checks else None


def _period_kind(ctx: dict) -> tuple[str, str] | None:
    if ctx["dims"]:
        return None                       # a segment/slice, not the whole company
    if ctx["instant"]:
        return "instant", ctx["instant"]
    if ctx["start"] and ctx["end"]:
        days = (pd.Timestamp(ctx["end"]) - pd.Timestamp(ctx["start"])).days + 1
        if 80 <= days <= 100:
            return "quarter", ctx["end"]
        if 350 <= days <= 380:
            return "year", ctx["end"]
        if 170 <= days <= 190:
            return "half", ctx["end"]
    return None


def extract_items(path: Path, company: tuple | None = None) -> tuple[pd.DataFrame, str]:
    """Long table of our line items: (kind, period_end, item, value) — money already in ₹ crore."""
    facts, contexts, units = parse_file(path)
    basis = report_basis(facts, path)
    if company is not None and belongs_to(facts, *company) is False:
        return pd.DataFrame(columns=["kind", "period_end", "item", "value"]), f"other:{company_ids(facts).get('symbol') or company_ids(facts).get('scrip')}"
    by_concept: dict[str, list[Fact]] = {}
    for f in facts:
        if f.value is not None:
            by_concept.setdefault(f.concept.lower(), []).append(f)
    rows = []
    for item, names in CONCEPTS.items():
        for name in names:
            hits = by_concept.get(name.lower())
            if not hits:
                continue
            for f in hits:
                pk = _period_kind(contexts.get(f.context, {"dims": True}))
                if not pk:
                    continue
                kind, end = pk
                v = f.value if item in NOT_MONEY or units.get(f.unit) in ("per_share", "pure") else f.value / CRORE
                rows.append((kind, end, item, v))
            break  # first matching concept name wins
    df = pd.DataFrame(rows, columns=["kind", "period_end", "item", "value"]).drop_duplicates(["kind", "period_end", "item"])
    return df, basis


# ---------------- to the tables ratios.py reads ----------------
def to_financials(items: pd.DataFrame) -> pd.DataFrame:
    """Turn extracted items into rows of `financials(section, item, period_end, value)` with Screener-style names.

    Screener's quarterly 'Expenses' are operating expenses (excluding interest and depreciation), so:
        Expenses = Total expenses − Finance costs − Depreciation,   Operating Profit = Sales − Expenses
    """
    out = []

    def wide(kind):
        d = items[items["kind"] == kind]
        return d.pivot_table(index="period_end", columns="item", values="value", aggfunc="first") if len(d) else pd.DataFrame()

    def col(df, name):
        return df[name] if name in df else pd.Series(float("nan"), index=df.index)

    for kind, section in (("quarter", "quarterly"), ("year", "annual_pl")):
        w = wide(kind)
        if w.empty:
            continue
        sales, total_exp = col(w, "Sales"), col(w, "Total Expenses")
        interest, dep = col(w, "Interest").fillna(0), col(w, "Depreciation").fillna(0)
        tax = col(w, "Tax").fillna(col(w, "Current tax").fillna(0) + col(w, "Deferred tax").fillna(0))
        expenses = total_exp - interest - dep
        derived = {"Sales": sales, "Expenses": expenses, "Operating Profit": sales - expenses,
                   "Other Income": col(w, "Other Income"), "Depreciation": col(w, "Depreciation"),
                   "Interest": col(w, "Interest"), "Exceptional items": col(w, "Exceptional items"),
                   "Profit before tax": col(w, "Profit before tax"), "Tax": tax, "Net profit": col(w, "Net profit"),
                   "Net profit to owners": col(w, "Net profit to owners"), "EPS basic (₹)": col(w, "EPS basic (₹)")}
        if section == "annual_pl":
            for extra in ("Raw Material Cost", "Employee Cost", "Other Expenses"):
                derived[extra] = col(w, extra)
        for item, s in derived.items():
            for d, v in s.dropna().items():
                out.append((section, item, d, float(v)))

    # share count: paid-up capital (₹ crore) ÷ face value (₹ per share) = number of shares in crore
    sh = items[items["item"].isin(["Paid-up capital", "Face value (₹)"])]
    if len(sh):
        sw = sh.pivot_table(index="period_end", columns="item", values="value", aggfunc="first")
        if {"Paid-up capital", "Face value (₹)"}.issubset(sw.columns):
            shares = sw["Paid-up capital"] / sw["Face value (₹)"].replace(0, float("nan"))
            for d, v in shares.dropna().items():
                out.append(("derived", "Adjusted Equity Shares in Cr", d, float(v)))

    inst = wide("instant")
    if not inst.empty:
        borrow = col(inst, "Borrowings (non-current)").fillna(0) + col(inst, "Borrowings (current)").fillna(0)
        bs = {"Equity Share Capital": col(inst, "Equity Share Capital"), "Reserves": col(inst, "Reserves"),
              "Borrowings": borrow.where(col(inst, "Equity Share Capital").notna()),
              "Receivables": col(inst, "Receivables"), "Net Block": col(inst, "Net Block"),
              "Capital Work in Progress": col(inst, "Capital Work in Progress"),
              "Cash & Bank": col(inst, "Cash & Bank"), "Total Assets": col(inst, "Total Assets")}
        for item, s in bs.items():
            for d, v in s.dropna().items():
                out.append(("balance_sheet", item, d, float(v)))

    yr = wide("year")
    for item in ("Cash from Operating Activity", "Cash from Investing Activity", "Cash from Financing Activity"):
        if not yr.empty and item in yr:
            for d, v in yr[item].dropna().items():
                out.append(("cash_flow", item, d, float(v)))
    return pd.DataFrame(out, columns=["section", "item", "period_end", "value"])
