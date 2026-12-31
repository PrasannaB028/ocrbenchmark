"""Form 20 (application for registration of a motor vehicle) -> all form items + RC-style details.

The printed form is a list of rows: ``number | label | : | value``. Values are vertically centred against
multi-line labels, so a value is assigned by the *row band* it falls in (top of this row to top of the next
row), not by being on the same text line as its label. Blank rows therefore stay blank.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, replace
from datetime import datetime
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

from invoice_ocr.schemas import OCRToken, PagePrediction
from invoice_ocr.validators import validate_chassis_vin, validate_mobile, validate_pan

from .address import split_address


@dataclass(frozen=True)
class FormItem:
    key: str
    number: str
    label: str
    anchor: str  # start of the printed label, lower case, letters and digits only
    form20_only: bool = False  # label that sale certificates / invoices do not carry


def _axles(prefix: str, number: str, title: str) -> List[FormItem]:
    return [
        FormItem(f"{prefix}_front", f"{number}a", f"{title} - front axle", "afrontaxle"),
        FormItem(f"{prefix}_rear", f"{number}b", f"{title} - rear axle", "brearaxle"),
        FormItem(f"{prefix}_other", f"{number}c", f"{title} - any other axle", "canyotheraxle"),
        FormItem(f"{prefix}_tandem", f"{number}d", f"{title} - tandem axle", "dtandemaxle"),
    ]


# In printed order: the matcher relies on it to tell repeated labels apart (14/34, 26/35, 30/32/36/37).
FORM_ITEMS: List[FormItem] = [
    FormItem("owner_name", "1", "Full name of registered owner", "fullnameoftheperson", True),
    FormItem("relation", "1", "Son/Wife/Daughter of", "sonwifedaughterof", True),
    FormItem("age", "2", "Age", "ageoftheperson", True),
    FormItem("permanent_address", "3", "Permanent address", "permanentaddress", True),
    FormItem("temporary_address", "4", "Temporary/Official address", "temporaryaddress", True),
    FormItem("ownership_type", "4A", "Ownership type", "ownershiptype", True),
    FormItem("duration_of_stay", "5", "Duration of stay at present address", "durationofstay", True),
    FormItem("pan_number", "6", "PAN number", "pannumber"),
    FormItem("place_of_birth", "7", "Place of birth", "placeofbirth", True),
    FormItem("migrated_to_india", "8", "If born outside India, when migrated", "ifplaceofbirth", True),
    FormItem("nominee_name", "9A", "Nominee name", "nomineename", True),
    FormItem("nominee_relationship", "9B", "Relationship with nominee", "relationshipwiththenominee", True),
    FormItem("dealer", "10", "Dealer / manufacturer name and address", "nameandaddressofdealer", True),
    FormItem("ex_army_or_imported", "11", "Ex-army / imported vehicle proof", "ifexarmyvehicle", True),
    FormItem("vehicle_class", "12", "Class of vehicle", "classofvehicle"),
    FormItem("vehicle_condition", "13", "Vehicle is new / ex-army / imported", "themotorvehicleis", True),
    FormItem("body_type", "14", "Type of body", "typeofbody"),
    FormItem("vehicle_type", "15", "Type of vehicle", "typeofvehicle"),
    FormItem("maker_name", "16", "Maker's name", "makersname"),
    FormItem("manufacture_month", "17", "Month and year of manufacture", "monthandyearofmanufactur"),
    FormItem("cylinders", "18", "Number of cylinders", "numberofcylinder"),
    FormItem("horse_power", "19", "Horse power", "horsepower"),
    FormItem("cubic_capacity", "20", "Cubic capacity", "cubiccapacity"),
    FormItem("model_name", "21", "Maker's classification (model)", "makersclassification"),
    FormItem("chassis_number", "22", "Chassis number", "chassisno"),
    FormItem("engine_number", "23", "Engine / motor number", "enginenumber"),
    FormItem("seating_capacity", "24", "Seating capacity (including driver)", "seatingcap"),
    FormItem("fuel", "25", "Fuel used", "fuelusedintheengine"),
    FormItem("unladen_weight", "26", "Unladen weight (kg)", "unladenweightkgs"),
    FormItem("previous_registration", "27", "Previous registration", "particularsofprevious", True),
    FormItem("colour", "28", "Colour", "colourorcolours"),
    FormItem("manufactured_location", "29", "Model manufactured location", "modelmanufacturedlocation", True),
    *_axles("tyres", "30", "Tyres"),
    FormItem("gross_weight_certified", "31a", "Gross vehicle weight - as certified", "aascertifiedby"),
    FormItem("gross_weight_registered", "31b", "Gross vehicle weight - to be registered", "btoberegistered"),
    *_axles("max_axle_weight", "32", "Maximum axle weight (kg)"),
    FormItem("overall_length", "33a", "Overall length", "aoveralllength"),
    FormItem("overall_width", "33b", "Overall width", "boverallwidth"),
    FormItem("overall_height", "33c", "Overall height", "coverallheight"),
    FormItem("overhang", "33d", "Over hang", "doverhang"),
    FormItem("trailer_body_type", "34", "Semi-trailer - type of body", "typeofbody"),
    FormItem("trailer_unladen_weight", "35", "Semi-trailer - unladen weight", "unladenweight"),
    *_axles("trailer_tyres", "36", "Semi-trailer tyres"),
    *_axles("trailer_max_axle_weight", "37", "Semi-trailer maximum axle weight (kg)"),
    FormItem("ac_fitted", "38", "AC fitted", "acfitted"),
    FormItem("gross_vehicle_weight", "39", "Gross vehicle weight (kg)", "grossvehicleweight"),
    FormItem("insurance", "40", "Insurance", "thevehicleiscoveredby", True),
    FormItem("insurance_exempted", "41", "Exempted from insurance", "thevehicleisexempted", True),
    FormItem("insurance_exemption_order", "41", "Exemption order enclosed", "therelevantorder", True),
    FormItem("fee_paid", "42", "Prescribed fee paid", "ihavepaidtheprescribed", True),
]
_ITEM = {i.key: i for i in FORM_ITEMS}

_NUMBER_RE = re.compile(r"^\s*\d{1,2}\s*[AB]?\s*\.")
_COLON_RE = re.compile(r"^\s*[:：]\s*$")
_BOUNDARY_RE = re.compile(
    r"^(iherebydeclare|completedonly|theaboveparticulars|thefollowingparticulars|numberdescription|"
    r"maximumaxle|signatureor|date$)|^\d{2}$"
)
_TITLE_RE = re.compile(r"form20(?!\d)|applicationforregistration")
_COLON_COLUMNS = (0.523, 0.444)  # printed colon positions on pages 1 and 2, as a share of page width
LOW_CONFIDENCE = 0.8
_DATE_RE = r"\d{1,2}\s*[-/ ]\s*(?:[A-Za-z]{3,9}|\d{1,2})\s*[-/ ]\s*\d{4}"

Value = Tuple[Optional[str], Optional[float], Optional[int]]  # text, confidence, page index
_EMPTY: Value = (None, None, None)


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _yc(t: OCRToken) -> float:
    return (t.bbox_xyxy[1] + t.bbox_xyxy[3]) / 2


def _page_width(page: PagePrediction) -> float:
    return float(page.image_width or max((t.bbox_xyxy[2] for t in page.tokens), default=1.0))


def _anchor_score(token: OCRToken, item: FormItem) -> float:
    text = _compact(re.sub(r"^\s*\d{1,2}\s*[AB]?\s*[.,:]?\s*(?=\w)", "", token.text))
    return _similar(text[: len(item.anchor)], item.anchor)


@lru_cache(maxsize=50_000)
def _similar(text: str, anchor: str) -> float:
    if text == anchor:
        return 1.0
    if len(text) < len(anchor) - 2:
        return 0.0
    pairs = {anchor[k : k + 2] for k in range(len(anchor) - 1)}
    if sum(text[k : k + 2] in pairs for k in range(len(text) - 1)) < 0.5 * len(pairs):
        return 0.0  # cheap test that rules out nearly every wrong label
    ratio = SequenceMatcher(None, text, anchor, autojunk=False).ratio()
    return ratio if ratio >= 0.86 else 0.0


def match_labels(pages: Sequence[PagePrediction], items: Sequence[FormItem] = FORM_ITEMS) -> List[Tuple[FormItem, int, OCRToken]]:
    """Best in-order alignment of printed labels to items (weighted LCS, so a missed label shifts nothing)."""
    cands: List[Tuple[int, OCRToken]] = []
    for pi, page in enumerate(pages):
        limit = 0.3 * _page_width(page)
        left = [t for t in page.tokens if t.bbox_xyxy[0] < limit]
        cands += [(pi, t) for t in sorted(left, key=_yc)]
    n, m = len(items), len(cands)
    score = [[_anchor_score(t, item) for _, t in cands] for item in items]
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            take = score[i][j] + best[i + 1][j + 1] if score[i][j] else 0.0
            best[i][j] = max(take, best[i + 1][j], best[i][j + 1])
    out: List[Tuple[FormItem, int, OCRToken]] = []
    i = j = 0
    while i < n and j < m:
        if score[i][j] and best[i][j] == score[i][j] + best[i + 1][j + 1]:
            out.append((items[i], cands[j][0], cands[j][1]))
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            j += 1
    return out


def is_form20(pages: Sequence[PagePrediction]) -> bool:
    """True when the document *starts* with a Form 20 (Form 21 / invoices share many vehicle labels)."""
    first = next((p for p in pages if p.tokens), None)
    if first is None:
        return False
    labels = [item for item, _, _ in match_labels([first])]
    own = sum(item.form20_only for item in labels)
    titled = any(_TITLE_RE.search(_compact(t.text)) for t in first.tokens)
    return own >= 5 or (titled and own >= 3)


def _join(tokens: Sequence[OCRToken], line_h: float) -> str:
    """Join value tokens in reading order; a line broken at a hyphen is glued back ("18-" + "Dec-2029")."""
    lines: List[List[OCRToken]] = []
    for t in sorted(tokens, key=_yc):
        if lines and _yc(t) - _yc(lines[-1][0]) < 0.5 * line_h:
            lines[-1].append(t)
        else:
            lines.append([t])
    out = ""
    for line in lines:
        text = " ".join(t.text.strip() for t in sorted(line, key=lambda t: t.bbox_xyxy[0]))
        out += text if not out or out.endswith("-") else " " + text
    return re.sub(r"\s+", " ", out).strip(" :：")


def _split_colons(page: PagePrediction) -> PagePrediction:
    """Goods-vehicle forms print ": 155 R13 LT 8PR" as one piece: separate the colon from its value."""
    tokens: List[OCRToken] = []
    for t in page.tokens:
        m = re.match(r"^\s*([:：])\s*(\S.*)$", t.text)
        if not m:
            tokens.append(t)
            continue
        x1, y1, x2, y2 = t.bbox_xyxy
        edge = x1 + min(0.3 * (y2 - y1), 0.5 * (x2 - x1))
        tokens.append(replace(t, text=":", bbox_xyxy=[x1, y1, edge, y2]))
        tokens.append(replace(t, text=m.group(2), bbox_xyxy=[edge, y1, x2, y2]))
    return replace(page, tokens=tokens)


def _read_rows(pages: Sequence[PagePrediction]) -> Dict[str, Value]:
    pages = [_split_colons(p) for p in pages]
    matches = match_labels(pages)
    values: Dict[str, Value] = {}
    for pi, page in enumerate(pages):
        rows = [(item, tok) for item, p, tok in matches if p == pi]
        if not rows:
            continue
        width = _page_width(page)
        line_h = statistics.median(t.bbox_xyxy[3] - t.bbox_xyxy[1] for _, t in rows)
        colons = [t for t in page.tokens if _COLON_RE.match(t.text)]
        # OCR sometimes reads the colon as other characters ("1", "44"): short, unsure text in the colon column.
        columns = [(t.bbox_xyxy[0] + t.bbox_xyxy[2]) / 2 for t in colons] + [c * width for c in _COLON_COLUMNS]
        colons += [
            t for t in page.tokens if len(t.text.strip()) <= 3 and t.confidence < 0.6 and not _COLON_RE.match(t.text)
            and any(abs((t.bbox_xyxy[0] + t.bbox_xyxy[2]) / 2 - c) < 0.7 * line_h for c in columns)
        ]
        colon_ids = {id(t) for t in colons}
        numbers = [t for t in page.tokens if _NUMBER_RE.match(t.text) and t.bbox_xyxy[0] < 0.2 * width]
        labels = {id(t) for _, t in rows}
        stops = [_yc(t) for t in page.tokens if id(t) not in labels and _BOUNDARY_RE.search(_compact(t.text))
                 and (t.bbox_xyxy[0] < 0.3 * width or _yc(t) > rows[-1][1].bbox_xyxy[3])
                 and (not re.fullmatch(r"\d{2}", _compact(t.text)) or re.search(r"\d\s*/\s*\d", t.text))]

        # Row top: number and colon are top-aligned, the label itself may be centred lower down.
        starts: List[float] = []
        prev = -1e9
        for _, lab in rows:
            y = _yc(lab)
            near = [_yc(t) for t in numbers + colons if prev + 0.5 * line_h < _yc(t) <= y + 0.4 * line_h
                    and y - _yc(t) < 3 * line_h]
            # The closest number/colon line above the label belongs to this row.
            starts.append(min(y, max(near)) if near else y)
            prev = y

        for idx, (item, lab) in enumerate(rows):
            start = starts[idx]
            after = starts[idx + 1 :] + stops + [_yc(t) for t in numbers + colons]
            end = min((y for y in after if y > start + 0.6 * line_h), default=start + 4 * line_h)
            own = [t for t in colons if abs(_yc(t) - start) < 0.5 * line_h]
            if own:
                left = min(t.bbox_xyxy[2] for t in own)
            elif colons:
                left = max(t.bbox_xyxy[2] for t in colons)
            else:
                left = (0.53 if int(re.match(r"\d+", item.number).group()) <= 24 else 0.45) * width
            taken = [
                t for t in page.tokens
                if id(t) not in labels and id(t) not in colon_ids
                and t.bbox_xyxy[0] >= left - 0.5 * line_h
                and start - 0.5 * line_h <= _yc(t) < end - 0.4 * line_h
            ]
            text = _join(taken, line_h)
            conf = min((t.confidence for t in taken), default=None)
            if not text and re.search(r"[:：]\s*\S", lab.text):  # OCR read "label : value" as one box
                text, conf = re.split(r"[:：]", lab.text, maxsplit=1)[1].strip(), lab.confidence
            if not re.search(r"[A-Za-z0-9]", text):
                text, conf = "", None
            values[item.key] = (text or None, conf, page.page_index)
    return values


def _to_rc_date(raw: Optional[str]) -> Optional[str]:
    """18-Dec-2029 -> 18-12-2029 (the format printed on the RC)."""
    if not raw:
        return None
    text = re.sub(r"\s*[-/ ]\s*", "-", raw.strip())
    for fmt in ("%d-%b-%Y", "%d-%B-%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, fmt).strftime("%d-%m-%Y")
        except ValueError:
            continue
    return raw


def parse_insurance(raw: Optional[str]) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {"company": None, "number": None, "valid_from": None, "valid_upto": None}
    if not raw:
        return out
    raw = re.sub(r"(?<=\d)\s*[~=_]\s*(?=[A-Za-z]{3})|(?<=[a-z]{3})\s*[~=_]\s*(?=\d{4})", "-", raw)
    m = re.search(r"[\s,.]*\b(?:cov[a-z]{1,6}\s*[a-z]{0,4}|policy)\s*(?:n[o0]|number)?\b[\s.,:\-]*([A-Z0-9][A-Z0-9/\-]*)", raw, re.I)
    period = re.search(rf"valid\s*from\s*[:\-]?\s*({_DATE_RE})\s*t[o0]\s*({_DATE_RE})", raw, re.I)
    cut = min((x.start() for x in (m, period) if x), default=len(raw))
    company = raw[:cut].strip(" ,")
    if re.search(r"\b(?:LTD|CO)$", company, re.I) and raw[cut : cut + 1] == ".":
        company += "."
    out["company"] = company or None
    if m:
        out["number"] = m.group(1).rstrip("-/")
    if period:
        out["valid_from"], out["valid_upto"] = _to_rc_date(period.group(1)), _to_rc_date(period.group(2))
    return out


def _read_headers(pages: Sequence[PagePrediction]) -> Dict[str, List[Value]]:
    """The "Owner / Mobile / Chassis" strip printed on top of every page."""
    found: Dict[str, List[Value]] = {"owner": [], "mobile": [], "chassis": []}
    for page in pages:
        height = float(page.image_height or max((t.bbox_xyxy[3] for t in page.tokens), default=1.0))
        strip = [t for t in page.tokens if _yc(t) < 0.14 * height and re.match(r"\s*(Owner|Mobile|Chassis)\b", t.text, re.I)]
        top = [t for t in page.tokens if any(abs(_yc(t) - _yc(s)) < 0.5 * (s.bbox_xyxy[3] - s.bbox_xyxy[1]) for s in strip)]
        text = " ".join(t.text for t in sorted(top, key=lambda t: t.bbox_xyxy[0]))
        conf = min((t.confidence for t in top), default=None)
        for key, rx in (
            ("owner", r"Owner(?:\s*[:：;.,]|\s)\s*(.+?)\s*(?:Mobile|Chassis|$)"),
            ("mobile", r"Mobile\s*(?:No)?\s*[.:：;,]*\s*[:：]?\s*(\d{10})\b"),
            ("chassis", r"((?=[A-Z0-9]*\d{4})[A-HJ-NPR-Z0-9OIQ]{17})(?![A-Z0-9])"),
        ):
            m = re.search(rx, text, re.I)
            if m:
                found[key].append((m.group(1).strip(), conf, page.page_index))
    return found


def clean_vin(text: str) -> str:
    """Chassis numbers never use I, O or Q, so those are always misread 1 or 0."""
    return re.sub(r"[^A-Z0-9]", "", text.upper()).translate(str.maketrans("IOQ", "100"))


def vote_chassis(item: Value, strips: Sequence[Value]) -> Tuple[Value, List[str]]:
    """The chassis number is printed up to four times. Combine the readings character by character."""
    reads = [(clean_vin(v[0]), v[1] or 0.5, v[2]) for v in [item, *strips] if v[0]]
    if not reads:
        return _EMPTY, []
    full = [r for r in reads if len(r[0]) == 17]
    if not full:
        return (item if item[0] else strips[0]), ["chassis_number_length_unusual"]
    base = max(full, key=lambda r: (sum(o[0] == r[0] for o in full), r[1]))
    alike = [r for r in full if sum(a == b for a, b in zip(r[0], base[0])) >= 13]
    voted = ""
    for k in range(17):
        votes: Dict[str, float] = {}
        for text, conf, _ in alike:
            votes[text[k]] = votes.get(text[k], 0.0) + conf
        voted += max(votes, key=lambda ch: votes[ch])
    flags = []
    if any(SequenceMatcher(None, r[0], voted, autojunk=False).ratio() < 0.75 for r in full):
        flags.append("chassis_number_differs_between_pages")
    elif sum(r[0] == voted for r in alike) < 2 and len({r[0] for r in alike}) > 1:
        flags.append("chassis_number_unclear")
    return (voted, max(r[1] for r in alike), item[2] if item[0] else base[2]), flags


def _search_text(pages: Sequence[PagePrediction], rx: str) -> Optional[Tuple["re.Match[str]", int]]:
    for page in pages:
        m = re.search(rx, re.sub(r"\s+", " ", page.raw_text or " ".join(t.text for t in page.tokens)), re.I)
        if m:
            return m, page.page_index
    return None


def _registering_authority(pages: Sequence[PagePrediction]) -> Value:
    for page in pages:
        for t in page.tokens:
            if not re.search(r"registeringauthority$", _compact(t.text)) or "signature" in t.text.lower():
                continue
            h = t.bbox_xyxy[3] - t.bbox_xyxy[1]
            below = [u for u in page.tokens if 0.5 * h < _yc(u) - _yc(t) < 2 * h
                     and abs(u.bbox_xyxy[0] - t.bbox_xyxy[0]) < 3 * h and re.search(r"[A-Za-z]{3}", u.text)
                     and not _NUMBER_RE.match(u.text)]
            if below:
                u = min(below, key=_yc)
                return u.text.strip(" .,"), u.confidence, page.page_index
    for page in pages:  # curled corner: take the office name itself
        for t in page.tokens[:14]:
            if re.fullmatch(r"[A-Z() .]{3,30}\s?(?:RTO|UO)\W*", t.text.strip()):
                return t.text.strip(" .,"), t.confidence, page.page_index
    return _EMPTY


# RC labels in the order the Virtual RC shows them. False = the Form 20 has no such item (issued at registration).
RC_LAYOUT: List[Tuple[str, str, bool]] = [
    ("registration_number", "Registration No.", False),
    ("rc_status", "RC Status", False),
    ("name", "Name", True),
    ("relation_name", "Son / Daughter / Wife of", True),
    ("address", "Address", True),
    ("city", "City / District", True),
    ("state", "State", True),
    ("pincode", "Pincode", True),
    ("chassis_number", "Chassis No.", True),
    ("engine_number", "Engine No.", True),
    ("maker_name", "Maker Name", True),
    ("model_name", "Model Name", True),
    ("registration_date", "Registration Date", False),
    ("tax_valid_upto", "Tax Valid Upto", False),
    ("vehicle_class", "Vehicle Class", True),
    ("fuel_type", "Fuel Type", True),
    ("emission_norm", "Emission Norm", False),
    ("color", "Color", True),
    ("gvw", "GVW", True),
    ("seat_capacity", "Seat Capacity", True),
    ("standing_capacity", "Standing Capacity", False),
    ("financier", "Financier", True),
    ("insurance_company", "Insurance Company", True),
    ("insurance_policy_number", "Insurance Policy No.", True),
    ("insurance_valid_upto", "Insurance Valid UpTo", True),
    ("fitness_valid_upto", "Fitness Valid UpTo", False),
    ("pucc_number", "PUCC No.", False),
    ("pucc_valid_upto", "PUCC Valid UpTo", False),
    ("registering_authority", "Registering Authority", True),
]
RC_CORE = ("name", "chassis_number", "engine_number", "model_name")


def extract_form20(pages: Sequence[PagePrediction], scan_rows: Optional[Dict[str, Value]] = None) -> Dict[str, Any]:
    """``scan_rows``: item values already placed by ``layout`` for scanned pages (digital pages are read here)."""
    rows = _read_rows([p for p in pages if p.route_used != "scan"])
    rows.update(scan_rows or {})
    headers = _read_headers(pages)
    flags: List[str] = []

    def row(key: str) -> Value:
        return rows.get(key, _EMPTY)

    def derived(value: Optional[str], src: Value) -> Value:
        return (value, src[1], src[2]) if value else _EMPTY

    def id_value(key: str) -> Value:  # chassis / engine numbers never contain spaces
        v = row(key)
        return derived(re.sub(r"\s+", "", v[0]).upper() if v[0] else None, v)

    rows["chassis_number"], rows["engine_number"] = id_value("chassis_number"), id_value("engine_number")

    # The page strip repeats owner and chassis: use it to fill a gap, correct misreads and catch mixed-up pages.
    owner = row("owner_name")
    if not owner[0] and headers["owner"]:
        rows["owner_name"] = headers["owner"][0]
        flags.append("owner_name_taken_from_page_header")
    elif owner[0]:
        full = _compact(owner[0])
        spaced = [v[0] for v in headers["owner"] if _compact(v[0]) == full and v[0].count(" ") > owner[0].count(" ")]
        if spaced and owner[1] != 1.0:  # the scan lost a space that the page strip still shows
            rows["owner_name"] = (max(spaced, key=lambda s: s.count(" ")), owner[1], owner[2])
        for v in headers["owner"]:  # a long name is wrapped in the strip, so only its start is compared
            part = _compact(v[0])
            if SequenceMatcher(None, full[: len(part)], part, autojunk=False).ratio() < 0.7:
                flags.append("owner_name_differs_between_pages")
                break
    rows["chassis_number"], chassis_flags = vote_chassis(row("chassis_number"), headers["chassis"])
    flags += chassis_flags
    chassis = row("chassis_number")
    if chassis[0] and not validate_chassis_vin(chassis[0]):
        flags.append("chassis_number_format_unusual")

    relation = re.match(r"^\s*([SWDC])\s*/\s*[O0]\s*[:.\-]?\s*(.*)$", row("relation")[0] or "", re.I)
    relation_name = relation.group(2).strip() if relation else row("relation")[0]
    ins_src = row("insurance")
    ins = parse_insurance(ins_src[0])

    given = scan_rows or {}
    hyp_type, financier = given.get("hypothecation_type", _EMPTY), given.get("financier", _EMPTY)
    hit = _search_text([p for p in pages if p.route_used != "scan"], r"Hypothecation\s*Details\s*[:：]?(.*?)(?:Strike\b|Signature|$)")
    if hit:
        block, pidx = hit[0].group(1), hit[1]
        conf = min((t.confidence for p in pages if p.page_index == pidx for t in p.tokens
                    if re.search(r"financier.?s?\s*name", t.text, re.I)), default=None)
        names = re.findall(r"Financier.{0,2}?s?\s*Name\s*[:：]?\s*(.*?)\s*(?=,?\s*\(\d+\)|$)", block, re.I)
        types = re.findall(r"Hypothecation\s*Type\s*[:：]?\s*([A-Z]+)", block, re.I)
        financier = derived(", ".join(n.strip(" ,") for n in names if n.strip(" ,")) or None, (None, conf, pidx))
        hyp_type = derived(", ".join(types) or None, (None, conf, pidx))

    reg_no = _EMPTY
    hit = _search_text(pages, r"assigned\s*the\s*Registration\s*number\s*([A-Z]{2}\s?\d{1,2}\s?[A-Z]{0,3}\s?\d{1,4})\b")
    if hit:
        reg_no = (re.sub(r"\s", "", hit[0].group(1)).upper(), None, hit[1])

    authority = _registering_authority(pages)
    gvw = next((row(k) for k in ("gross_vehicle_weight", "gross_weight_registered", "gross_weight_certified")
                if (row(k)[0] or "0").strip("0. ")), _EMPTY)
    rc_values: Dict[str, Value] = {
        "registration_number": reg_no,
        "name": row("owner_name"),
        "relation_name": derived(relation_name, row("relation")),
        "address": row("permanent_address") if row("permanent_address")[0] else row("temporary_address"),
        "chassis_number": chassis,
        "engine_number": row("engine_number"),
        "maker_name": row("maker_name"),
        "model_name": row("model_name"),
        "vehicle_class": row("vehicle_class"),
        "fuel_type": row("fuel"),
        "color": row("colour"),
        "gvw": gvw,
        "seat_capacity": row("seating_capacity"),
        "financier": financier,
        "insurance_company": derived(ins["company"], ins_src),
        "insurance_policy_number": derived(ins["number"], ins_src),
        "insurance_valid_upto": derived(ins["valid_upto"], ins_src),
        "registering_authority": authority,
    }

    for key, text in split_address(rc_values["address"][0]).items():
        rc_values[key] = derived(text, rc_values["address"])

    def entry(label: str, v: Value, **extra: Any) -> Dict[str, Any]:
        return {"label": label, "value": v[0], "confidence": round(float(v[1]), 4) if v[1] is not None else None,
                "page_index": v[2], **extra}

    rc_details = {}
    for key, label, on_form in RC_LAYOUT:
        v = rc_values.get(key, _EMPTY)
        rc_details[key] = entry(label, v, status="found" if v[0] else ("blank" if on_form else "not_in_form20"))

    form_fields: Dict[str, Any] = {}
    for i in FORM_ITEMS:
        form_fields[i.key] = entry(i.label, row(i.key), number=i.number)
        if i.key.endswith("_address"):
            kind = i.key.split("_")[0]
            for part, text in split_address(row(i.key)[0]).items():
                title = {"city": "city / district", "state": "state", "pincode": "pincode"}[part]
                form_fields[f"{kind}_{part}"] = entry(f"{kind.capitalize()} address - {title}", derived(text, row(i.key)), number=i.number)
    mobile = headers["mobile"][0] if headers["mobile"] else _EMPTY
    for key, label, v in (
        ("mobile", "Mobile number", mobile),
        ("registering_authority", "Registering authority", authority),
        ("insurance_valid_from", "Insurance valid from", derived(ins["valid_from"], ins_src)),
        ("hypothecation_type", "Hypothecation type", hyp_type),
        ("financier", "Financier", financier),
    ):
        form_fields[key] = entry(label, v, number="")
    digital = [p for p in pages if p.route_used != "scan"]
    for key, label, rx in (  # small print that is only read on digital forms
        ("registration_applied", "Registration applied for (NEW / TEMPREG)", r"assigned the Registration number\s*([A-Z0-9]+)"),
        ("printed_on", "Printed on", r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4},? \d{1,2}:\d\d)\b"),
    ):
        hit = _search_text(digital, rx)
        if hit:
            form_fields[key] = entry(label, (hit[0].group(1), 1.0, hit[1]), number="")

    flags += [f"low_confidence_{k}" for k, f in rc_details.items()
              if f["confidence"] is not None and f["confidence"] < LOW_CONFIDENCE]
    missing = [k for k in RC_CORE if not rc_values[k][0]]
    if missing or any(f.endswith("_differs_between_pages") for f in flags):
        quality = "review_needed"
    else:
        quality = "partial" if flags else "complete"
    return {"rc_details": rc_details, "form20_fields": form_fields, "missing_core_fields": missing,
            "quality": quality, "flags": flags}
