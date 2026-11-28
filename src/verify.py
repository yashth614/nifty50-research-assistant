"""Check that every number in an answer appears in the evidence the tools returned."""
import re

# A number not glued to letters (so S3, FY25, Q2 are skipped), with optional commas and decimals.
NUM_RE = re.compile(r"(?<![A-Za-z0-9_.])[-−]?\d[\d,]*(?:\.\d+)?")


def extract_numbers(text: str) -> list[float]:
    out = []
    for m in NUM_RE.finditer(text):
        s = m.group().replace(",", "").replace("−", "-").rstrip(".")
        try:
            out.append(float(s))
        except ValueError:
            pass
    return out


def _ignorable(v: float) -> bool:
    is_int = float(v).is_integer()
    return is_int and (0 <= v <= 12 or 1990 <= v <= 2100)  # small counts, list numbers, years


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.011 * abs(b), 0.051)


def matches(v: float, evidence: list[float], unit_scales=(1, 100, 0.01)) -> bool:
    return any(_close(v, e * s) for e in evidence for s in unit_scales)


def unverified_numbers(answer: str, evidence_text: str) -> list[float]:
    ev = extract_numbers(evidence_text)
    bad = [v for v in extract_numbers(answer) if not _ignorable(v) and not matches(v, ev)]
    return sorted(set(bad))
