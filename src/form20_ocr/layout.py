"""Turn detected text lines of a scanned Form 20 page into (form item -> value).

1. ``flatten``     : straighten tilted / curved pages, using the slope of the printed lines themselves.
2. ``find_columns``: locate the label column and the value column.
3. ``assign_rows`` : place value lines on form items with dynamic programming. Position, printed order and value type
                     (a chassis looks like a chassis) are weighed together, so labels hidden by a photo, stamp or
                     blur do not shift the rows below them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .engine import Box


@dataclass(eq=False)
class Line:
    """A text line in flattened coordinates (x, y = left edge and vertical centre)."""

    box: Box
    x: float
    y: float
    h: float

    @property
    def text(self) -> str:
        return self.box.text


def flatten(boxes: Sequence[Box]) -> List[Line]:
    if not boxes:
        return []
    h = float(np.median([b.height for b in boxes]))
    wide = [b for b in boxes if b.width > 7 * b.height and abs(b.slope) < 0.2]
    x0 = float(np.median([b.x1 for b in boxes]))
    size = max(b.x2 for b in boxes) or 1.0
    coef = np.zeros(5)

    def terms(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return np.stack([np.ones_like(x), x, y, x * y, x * x], 1)

    if len(wide) >= 8:
        x = np.array([(b.cx - x0) / size for b in wide])
        y = np.array([b.cy / size for b in wide])
        s = np.array([b.slope for b in wide])
        w = np.sqrt([b.width / size for b in wide])
        for _ in range(6):  # robust least squares: outliers (stamps, signatures) lose weight
            a = terms(x, y) * w[:, None]
            reg = np.diag([0, 0.05, 0.05, 0.1, 0.1])
            coef = np.linalg.solve(a.T @ a + reg, a.T @ (s * w))
            r = np.abs(s - terms(x, y) @ coef)
            w = np.sqrt([b.width / size for b in wide]) / np.sqrt(1 + (r / max(0.003, np.median(r))) ** 2)
    out = []
    for b in boxes:  # the line slope integrated from x0 to x gives how far the line has drifted
        x, y = (b.cx - x0) / size, b.cy / size
        a, bx, cy, dxy, exx = coef
        drift = (a * x + bx * x * x / 2 + cy * x * y + dxy * x * x * y / 2 + exx * x**3 / 3) * size
        out.append(Line(b, b.x1, b.cy - drift, h))
    return out


def _column(lines: Sequence[Line], lo: float, hi: float, tol: float, lean: float = 0.12) -> Optional[Tuple[float, float]]:
    """Straight left edge ``x = p + q*y`` shared by most lines with ``lo <= x <= hi``."""
    pts = np.array([(l.x, l.y) for l in lines if lo <= l.x <= hi])
    if len(pts) < 3:
        return None
    best, best_n = None, 0.0
    span = np.ptp(pts[:, 1]) or 1.0
    for i in range(len(pts)):
        for j in range(i, len(pts)):
            dy = pts[j, 1] - pts[i, 1]
            q = (pts[j, 0] - pts[i, 0]) / dy if abs(dy) > 0.15 * span else (0.0 if i == j else None)
            if q is None or abs(q) > lean:
                continue
            p = pts[i, 0] - q * pts[i, 1]
            d = np.abs(pts[:, 0] - p - q * pts[:, 1]) / tol
            n = float(np.clip(1 - d, 0, 1).sum())
            if n > best_n + 1e-6:
                best, best_n = (p, q), n
    return best


def find_columns(lines: Sequence[Line], width: float) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    if not lines:
        return None, None
    h = lines[0].h
    text = [l for l in lines if l.box.width > 1.2 * l.h]
    label = _column([l for l in text if l.box.width > 4 * l.h], 0, 0.4 * width, 0.8 * h)
    if label is None:
        return None, None
    at = lambda l: l.x - label[0] - label[1] * l.y  # distance right of the label column
    # The list starts below the page strip and title, which would pull the value column sideways.
    top = min((l.y for l in text if abs(at(l)) < h and l.box.width > 4 * h), default=0.0) - h
    right = [l for l in text if 14 * h < at(l) < 36 * h and l.y > top]
    value = _column([Line(l.box, at(l), l.y, h) for l in right], 0, 1e9, 1.0 * h, lean=0.03)
    return label, (value[0] + label[0], value[1] + label[1]) if value else None


def merge_lines(lines: Sequence[Line]) -> List[List[Line]]:
    """Group pieces of the same printed line (left to right)."""
    out: List[List[Line]] = []
    for l in sorted(lines, key=lambda l: l.y):
        for g in reversed(out[-3:]):
            if abs(l.y - g[0].y) < 0.45 * l.h and all(
                l.box.cx > o.box.x2 or l.box.x2 < o.box.cx or l.x > o.box.cx for o in g
            ):
                g.append(l)
                break
        else:
            out.append([l])
    return [sorted(g, key=lambda l: l.x) for g in out]


# ------------------------------------------------------------------------------------------------------------------
# What a value of each item looks like. +: matches, -: clearly something else, 0: free text.
# ------------------------------------------------------------------------------------------------------------------
_MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"


@lru_cache(maxsize=20_000)
def looks_like(kind: str, text: str) -> float:
    t = re.sub(r"\s+", " ", text.strip())
    c = re.sub(r"[^A-Z0-9]", "", t.upper())
    digits = sum(ch.isdigit() for ch in c)
    if not c:
        return -3
    vin = 15 <= len(c) <= 19 and digits >= 5 and " " not in t.strip()
    month = bool(re.fullmatch(rf"\W*(?:{_MONTHS}|\w{{3}})\W{{0,2}}(?:19|20)\d\d\W*", t, re.I))
    if kind == "text":  # names, addresses, dealer: any words, but not a typed value of another row
        return -3 if vin or month else 0
    if kind == "words":
        return -3 if vin or month or digits > len(c) / 2 else 0.3
    rules: Dict[str, Tuple[bool, float]] = {
        "relation": (bool(re.match(r"\W*[SWDC]\s*[/|I1l]\s*[O0Q]", t, re.I)), 0),
        "address": (digits >= 6 and bool(re.search(r"[1-9]\d{5}$", c)), 0),
        "ownership": (bool(re.search(r"INDIV|FIRM|COMPAN|SOCIET|TRUST|GOVT|GOVER|PROPR|PARTNER|MULTIPLE", c)), -2),
        "pan": (bool(re.fullmatch(r"[A-Z]{5}[A-Z0-9]{4}[A-Z]", c)) and digits >= 2, -3),
        "class": (bool(re.search(r"MOTOR|M0TOR|CAR|CAB|GOODS|CYCLE|SCOOT|BUS|AMBUL|VEHIC|TRACT|MOPED|RICK", c)), -1),
        "condition": (bool(re.fullmatch(r"NEW|N[EF]W|EXARMY|IMPORTED|INUSE.*", c)), -3),
        "code": (bool(re.fullmatch(r"L[MPG]V|LMV|HMV|MMV|HGV|MGV|HPV|MPV|2WN|2WT|[234]W\w{0,3}|LTV", c)), -1),
        "maker": (bool(re.search(r"LTD|LIMITED|INDIA|MOTOR|PVT", c)), -1),
        "month": (month, -4),
        "int2": (bool(re.fullmatch(r"\d{1,2}", c)) and "." not in t, -4),
        "decimal": (bool(re.fullmatch(r"\W*\d{1,5}\s?[.,]\s?\d{1,2}\W*", t)), -4),
        "chassis": (vin, -4),
        "engine": (7 <= len(c) <= 17 and digits >= 4 and not month and len(t.split()) == 1, -3),
        "fuel": (bool(re.search(r"PETR|DIES|CNG|LPG|EV$|ELECTR|HYBRID|BATTER|E20", c)), -3),
        "weight": (bool(re.fullmatch(r"\d{2,5}", c)) and "." not in t, -4),
        "made": (bool(re.search(r"MANUF|INDIA", c)), -2),
        "yesno": (c in {"YES", "NO", "YE5", "N0", "Y"}, -4),
        "size": (digits > 0, -2),
        "insurance": (bool(re.search(r"INSUR|ASSUR|COVER|VALID|LTD|\d{4}", t.upper())), -0.5),
        "rare": (False, -2.5),
    }
    ok, bad = rules[kind]
    if kind == "engine" and ok and vin:
        return 0.5  # engine numbers can be long, but a 17-character number is more likely the chassis
    return 3 if ok else bad


@dataclass(frozen=True)
class Row:
    key: str
    top: float  # first printed line of the row, in line heights from the top of the list
    end: float
    kind: str
    max_lines: int = 1
    label_shift: float = 0.0  # label is centred lower than the row top


def _rows(spec: Sequence[Tuple[str, float, float, str, int]]) -> List[Row]:
    shift = {"temporary_address": 0.5, "insurance": 0.5}
    return [Row(k, a, b, kind, n, shift.get(k, 0.0)) for k, a, b, kind, n in spec]


PAGE1 = _rows([
    ("owner_name", 0, 2, "text", 3), ("relation", 2, 3, "relation", 2), ("age", 3, 4, "int2", 1),
    ("permanent_address", 4, 13, "address", 7), ("temporary_address", 13, 15, "address", 4),
    ("ownership_type", 15, 16, "ownership", 1), ("duration_of_stay", 16, 17, "rare", 1), ("pan_number", 17, 18, "pan", 1),
    ("place_of_birth", 18, 19, "rare", 1), ("migrated_to_india", 19, 20, "rare", 1), ("nominee_name", 20, 21, "words", 1),
    ("nominee_relationship", 21, 22, "words", 1), ("dealer", 22, 27, "text", 6), ("ex_army_or_imported", 27, 32, "rare", 2),
    ("vehicle_class", 32, 34, "class", 1), ("vehicle_condition", 34, 37, "condition", 1), ("body_type", 37, 38, "words", 2),
    ("vehicle_type", 38, 39, "code", 1), ("maker_name", 39, 40, "maker", 2), ("manufacture_month", 40, 41, "month", 1),
    ("cylinders", 41, 42, "int2", 1), ("horse_power", 42, 43, "decimal", 1), ("cubic_capacity", 43, 44, "decimal", 1),
    ("model_name", 44, 45, "text", 2), ("chassis_number", 45, 46, "chassis", 1), ("engine_number", 46, 48, "engine", 1),
    ("seating_capacity", 48, 49, "int2", 1),
])
PAGE2 = _rows([
    ("fuel", 0, 1, "fuel", 1), ("unladen_weight", 1, 2, "weight", 1), ("previous_registration", 2, 4, "rare", 1),
    ("colour", 4, 6, "words", 2), ("manufactured_location", 6, 7, "made", 1),
    *[(f"tyres_{k}", 11 + i, 12 + i, "size", 1) for i, k in enumerate(("front", "rear", "other", "tandem"))],
    ("gross_weight_certified", 16, 18, "weight", 1), ("gross_weight_registered", 18, 19, "weight", 1),
    *[(f"max_axle_weight_{k}", 20 + i, 21 + i, "size", 1) for i, k in enumerate(("front", "rear", "other", "tandem"))],
    ("overall_length", 24, 25, "size", 1), ("overall_width", 25, 26, "size", 1), ("overall_height", 26, 27, "size", 1),
    ("overhang", 27, 28, "size", 1), ("trailer_body_type", 34, 35, "rare", 1), ("trailer_unladen_weight", 35, 36, "weight", 1),
    *[(f"trailer_tyres_{k}", 37 + i, 38 + i, "size", 1) for i, k in enumerate(("front", "rear", "other", "tandem"))],
    *[(f"trailer_max_axle_weight_{k}", 42 + i, 43 + i, "size", 1) for i, k in enumerate(("front", "rear", "other", "tandem"))],
    ("ac_fitted", 46, 47, "yesno", 1), ("gross_vehicle_weight", 47, 48, "weight", 1), ("insurance", 48, 51, "insurance", 5),
    ("insurance_exempted", 51, 52, "rare", 1), ("insurance_exemption_order", 52, 53, "rare", 1), ("fee_paid", 53, 55, "rare", 1),
])
ROWS: Dict[str, Tuple[int, Row]] = {r.key: (n, r) for n, rows in enumerate((PAGE1, PAGE2)) for r in rows}


def row_positions(rows: Sequence[Row], labels: Dict[str, float], pitch: float) -> Callable[[float], float]:
    """Map "printed line number" to y, interpolating between the labels that were read."""
    pts = sorted((r.top + r.label_shift, labels[r.key]) for r in rows if r.key in labels)
    good: List[Tuple[float, float]] = []
    for t, y in pts:  # keep an increasing sequence
        if not good or y > good[-1][1] + 0.3 * pitch:
            good.append((t, y))
    ts, ys = [p[0] for p in good], [p[1] for p in good]
    if len(ts) >= 4:
        steps = [(y2 - y1) / (t2 - t1) for (t1, y1), (t2, y2) in zip(good, good[1:]) if t2 > t1]
        pitch = float(np.median(steps))

    def at(t: float) -> float:
        if t <= ts[0]:
            return ys[0] - (ts[0] - t) * pitch
        if t >= ts[-1]:
            return ys[-1] + (t - ts[-1]) * pitch
        return float(np.interp(t, ts, ys))

    return at


def assign_rows(rows: Sequence[Row], labels: Dict[str, float], values: Sequence[List[Line]], h: float) -> Dict[str, List[List[Line]]]:
    """Best monotone placement of value lines on rows. ``values`` are merged lines sorted by y."""
    if not labels or not values:
        return {}
    at = row_positions(rows, labels, 1.02 * h)
    pitch = max(0.5 * h, (at(rows[-1].top) - at(rows[0].top)) / max(1.0, rows[-1].top - rows[0].top))
    bands = [(at(r.top) - 0.5 * pitch, at(r.end) - 0.5 * pitch) for r in rows]
    n, m = len(rows), len(values)
    y = [float(np.mean([l.y for l in g])) for g in values]
    text = [" ".join(l.text for l in g) for g in values]
    conf = [min(l.box.conf for l in g) for g in values]

    def cost(i: int, j: int, count: int) -> float:
        lo, hi = bands[i]
        off = max(lo - y[j], y[j] - hi, 0.0) / pitch
        mid = abs(y[j] - (lo + hi) / 2) / pitch
        look = looks_like(rows[i].kind, text[j])
        if rows[i].kind == "relation" and count:
            look = -0.5 if look == 0 else -2
        elif rows[i].kind == "address" and look == 0 and looks_like("text", text[j]) < 0:
            look = -3
        if rows[i].kind == "address" and count and j and looks_like("address", text[j - 1]) > 0:
            look = -4  # the PIN code ends an address, so the next line starts another one
        return look - 1.6 * off - 0.12 * min(mid, 3) - (0.4 if rows[i].max_lines == 1 and off > 0.6 else 0)

    drop = [-0.4 - 2.2 * max(0.0, min(1.0, (c - 0.5) * 2)) for c in conf]
    neg = -1e9
    width = max(r.max_lines for r in rows)
    # best[i][c] after handling j lines: the last placed line sits on row i as its c-th line
    best = {(-1, 0): 0.0}
    back: List[Dict[Tuple[int, int], Tuple[Tuple[int, int], bool]]] = []
    for j in range(m):
        new: Dict[Tuple[int, int], float] = {}
        ptr: Dict[Tuple[int, int], Tuple[Tuple[int, int], bool]] = {}

        def offer(state: Tuple[int, int], score: float, prev: Tuple[int, int], used: bool) -> None:
            if score > new.get(state, neg):
                new[state], ptr[state] = score, (prev, used)

        for (i, c), sc in best.items():
            offer((i, c), sc + drop[j], (i, c), False)
            if i >= 0 and c < min(width, rows[i].max_lines):
                offer((i, c + 1), sc + cost(i, j, c), (i, c), True)
            for k in range(i + 1, n):
                offer((k, 1), sc + cost(k, j, 0), (i, c), True)
        best = new
        back.append(ptr)
    state = max(best, key=lambda s: best[s])
    out: Dict[str, List[List[Line]]] = {}
    for j in range(m - 1, -1, -1):
        prev, used = back[j][state]
        if used:
            out.setdefault(rows[state[0]].key, []).insert(0, values[j])
        state = prev
    return out
