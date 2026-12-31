"""Other vehicle papers: RC (virtual, card or smart card) and HSRP (plate photo or order receipt). Anything else is refused."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .address import split_address
from .engine import Box
from .form import RC_LAYOUT

NAMES = {"form20": "Form 20", "rc": "RC", "hsrp": "HSRP"}

RC_LABELS: Dict[str, Tuple[str, ...]] = {
    "registration_number": ("registrationno", "registrationnumber", "regnno", "regnnumber", "regno", "vehicleno", "vehiclenumber"),
    "rc_status": ("rcstatus", "vehiclestatus"),
    "name": ("name", "ownername", "ownersname", "nameofowner", "registeredowner", "nameofregisteredowner"),
    "relation_name": ("sondaughterwifeof", "sonwifedaughterof", "swdof", "fathersname", "fathername"),
    "address": ("address", "presentaddress", "permanentaddress"),
    "chassis_number": ("chassisno", "chassisnumber"),
    "engine_number": ("engineno", "enginenumber", "enginemotornumber", "enginemotorno", "motornumber"),
    "maker_name": ("makername", "makersname", "manufacturer", "manufacturername", "maker"),
    "model_name": ("modelname", "makersclassification", "makermodel", "model"),
    "registration_date": ("registrationdate", "dateofregn", "dateofregistration", "regndate", "regdate"),
    "registration_valid_upto": ("regnvalidity", "registrationvalidity", "registrationvalidupto", "regnvalidupto"),
    "tax_valid_upto": ("taxvalidupto", "taxupto", "taxpaidupto"),
    "vehicle_class": ("vehicleclass", "classofvehicle"),
    "body_type": ("bodytype", "typeofbody"),
    "fuel_type": ("fueltype", "fuel", "fuelused"),
    "emission_norm": ("emissionnorm", "emissionnorms"),
    "color": ("color", "colour"),
    "manufacture_month": ("monthyearofmfg", "mfgdate", "monthyearofmanufacture", "dateofmanufacture", "manufacturingdate"),
    "cylinders": ("noofcylinders", "numberofcylinders", "noofcyl"),
    "cubic_capacity": ("cubiccapacity", "cubiccap", "cubiccaphorsepower"),
    "wheel_base": ("wheelbase", "wheelbasemm"),
    "unladen_weight": ("unladenweight", "unladenweightkg", "unladenweightkgs"),
    "gvw": ("gvw", "ladenweight", "grossvehicleweight", "gvwkg"),
    "seat_capacity": ("seatcapacity", "seatingcapacity", "seatinginallcapacity", "seatingcap"),
    "standing_capacity": ("standingcapacity",),
    "financier": ("financier", "financiername", "hypothecatedto"),
    "insurance_company": ("insurancecompany", "insurancecompanyname"),
    "insurance_policy_number": ("insurancepolicyno", "insurancepolicynumber"),
    "insurance_valid_upto": ("insurancevalidupto", "insuranceupto"),
    "fitness_valid_upto": ("fitnessvalidupto", "fitnessupto"),
    "pucc_number": ("puccno", "puccnumber"),
    "pucc_valid_upto": ("puccvalidupto", "puccupto"),
    "registering_authority": ("registeringauthority", "registrationauthority", "issuingauthority"),
}
HSRP_LABELS: Dict[str, Tuple[str, ...]] = {
    "registration_number": (*RC_LABELS["registration_number"], "vehicleregistrationnumber", "vehicleregistrationno", "vehicleregno"),
    "name": ("ownername", "customername", "nameofowner", "billto"),
    "chassis_number": RC_LABELS["chassis_number"],
    "engine_number": RC_LABELS["engine_number"],
    "front_laser_code": ("frontlasercode", "frontlaserno", "frontlasernumber", "frontplatelasercode", "frontplatelaserno", "laseridfront"),
    "rear_laser_code": ("rearlasercode", "rearlaserno", "rearlasernumber", "rearplatelasercode", "rearplatelaserno", "laseridrear"),
    "order_number": ("orderno", "ordernumber", "orderid"),
    "order_date": ("orderdate", "bookingdate"),
    "fitment_date": ("fitmentdate", "affixationdate", "appointmentdate", "dateoffitment", "dateofaffixation"),
    "maker_name": ("vehiclemake", "vehiclemaker", "make", "oem", "makername"),
    "model_name": ("vehiclemodel", "modelname"),
    "vehicle_class": ("vehicleclass", "vehicletype", "vehiclecategory"),
    "fuel_type": ("fueltype", "fuel"),
}
_EXTRA = {
    "registration_valid_upto": "Registration Valid Upto", "body_type": "Body Type", "manufacture_month": "Month-Year of Manufacture",
    "cylinders": "No. of Cylinders", "cubic_capacity": "Cubic Capacity", "wheel_base": "Wheel Base", "unladen_weight": "Unladen Weight",
}
_HSRP_TITLES = {
    "registration_number": "Registration No.", "front_laser_code": "Front Laser Code", "rear_laser_code": "Rear Laser Code",
    "order_number": "Order No.", "order_date": "Order Date", "fitment_date": "Fitment Date", "name": "Name", "chassis_number": "Chassis No.",
    "engine_number": "Engine No.", "maker_name": "Maker Name", "model_name": "Model Name", "vehicle_class": "Vehicle Class", "fuel_type": "Fuel Type",
}
STATE_CODES = ("AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ SK TG TN TR TS UK UA UP WB").split()
_REG = re.compile(rf"(?:{'|'.join(STATE_CODES)})\d{{1,2}}[A-Z]{{0,3}}\d{{4}}|\d\dBH\d{{4}}[A-HJ-NP-Z]{{1,2}}")
_LASER = re.compile(r"\b[A-Z]{2}\s?\d{8,10}\b")
_WRONG = re.compile(r"taxinvoice|proforma|quotation|gstin|hsncode|suminsured|insureddeclared|netpremium|totalpremium|salecertificate|form21")


def compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def registration_number(text: str) -> Optional[str]:
    """Indian registration number, e.g. TN 48 AB 1234 or 22 BH 1234 AA."""
    c = re.sub(r"[^A-Z0-9]", "", text.upper())
    c = re.sub(r"^IND(?=[A-Z]{2}\d)", "", c)
    if _REG.fullmatch(c):
        return c
    m = re.fullmatch(r"([A-Z0-9]{2})([A-Z0-9]{2})([A-Z0-9]{1,3})([A-Z0-9]{4})", c)  # O/0, I/1, S/5, B/8 mixed up
    if m and 8 <= len(c) <= 11:
        digit, letter = str.maketrans("OQDILSBZ", "00011582"), str.maketrans("0158", "OISB")
        fixed = m.group(1).translate(letter) + m.group(2).translate(digit) + m.group(3).translate(letter) + m.group(4).translate(digit)
        changed = sum(a != b for a, b in zip(fixed, c))
        if _REG.fullmatch(fixed) and changed <= 2:
            return fixed
    return None


def _split_label(text: str, labels: Dict[str, Tuple[str, ...]]) -> Optional[Tuple[str, str]]:
    """(key, value printed on the same line) when the text is or starts with a known label."""
    head, colon, rest = text.partition(":")
    c = compact(head)
    if not c:
        return None
    best, score = None, 0.0
    for key, names in labels.items():
        for name in names:
            if c == name:
                return key, rest.strip()
            if len(name) >= 8 and abs(len(c) - len(name)) <= 2:
                r = SequenceMatcher(None, c, name, autojunk=False).ratio()
                if r > max(score, 0.86):
                    best, score = key, r
    if best:
        return best, rest.strip()
    for key, name in sorted(((k, n) for k, ns in labels.items() for n in ns if len(n) >= 8), key=lambda kn: -len(kn[1])):
        if not colon and c.startswith(name) and len(c) > len(name):
            seen = 0
            for i, ch in enumerate(text):
                seen += bool(re.match(r"[a-z0-9]", ch.lower()))
                if seen == len(name):
                    value = text[i + 1:].strip(" .:-")
                    return (key, value) if re.search(r"\d", value) else None
    return None


def read_pairs(boxes: Sequence[Box], labels: Dict[str, Tuple[str, ...]]) -> Dict[str, Tuple[str, float]]:
    """Values printed right of their label, after a colon, or directly below it; wrapped lines are joined."""
    found: List[Tuple[str, Box, str]] = []
    rest: List[Box] = []
    for b in sorted(boxes, key=lambda b: (b.cy, b.x1)):
        hit = _split_label(b.text, labels)
        if hit:
            found.append((hit[0], b, hit[1]))
        elif re.search(r"[A-Za-z0-9]", b.text):
            rest.append(b)
    parts: Dict[int, List[Box]] = {}
    for b in rest:
        h = max(1.0, b.height)
        row = [i for i, (_, l, _) in enumerate(found) if abs(l.cy - b.cy) < 0.6 * h and l.x2 < b.x1 + 0.5 * h]
        if row:
            i = max(row, key=lambda i: found[i][1].x2)
            if not found[i][2] or parts.get(i):
                parts.setdefault(i, []).append(b)
                continue
        above = [(b.cy - p.cy, i) for i, ps in [*parts.items(), *((i, [l]) for i, (_, l, v) in enumerate(found) if v)] for p in ps[-1:]
                 if 0.4 * h < b.cy - p.cy < 2.1 * h and (abs(p.x1 - b.x1) < 1.2 * h or abs(p.x2 - b.x2) < 1.2 * h)]
        if above:
            parts.setdefault(min(above)[1], []).append(b)
            continue
        over = [(b.cy - l.cy, i) for i, (_, l, v) in enumerate(found) if not v and i not in parts
                and 0.5 * h < b.cy - l.cy < 2.4 * h and abs(l.x1 - b.x1) < 1.5 * h]
        if over:
            parts.setdefault(min(over)[1], []).append(b)
    out: Dict[str, Tuple[str, float]] = {}
    for i, (key, l, inline) in enumerate(found):
        ps = parts.get(i, [])
        text = ""
        for t in [inline, *(p.text.strip() for p in ps)]:
            text += t if not text or text.endswith("-") else (" " + t if t else "")
        text = text.strip(" :")
        if text and key not in out:
            out[key] = (text, min([p.conf for p in ps] + ([l.conf] if inline else [])))
    return out


def _all_text(boxes: Sequence[Box]) -> str:
    return compact(" ".join(b.text for b in sorted(boxes, key=lambda b: b.cy)))


def _find_registration(boxes: Sequence[Box]) -> Optional[Tuple[str, float]]:
    good = [b for b in boxes if b.conf > 0.5 and b.text]
    for b in sorted(good, key=lambda b: -b.height):
        n = registration_number(b.text)
        if n:
            return n, b.conf
    for a in good:  # number on two lines (two-wheeler plate) or in two pieces
        for b in good:
            near = abs(a.cx - b.cx) < 3 * a.height and 0 < b.cy - a.cy < 2.2 * a.height
            beside = abs(a.cy - b.cy) < 0.5 * a.height and 0 < b.x1 - a.x2 < 2 * a.height
            if a is not b and (near or beside) and abs(a.height - b.height) < 0.5 * a.height:
                n = registration_number(a.text + b.text)
                if n:
                    return n, min(a.conf, b.conf)
    return None


def classify(boxes: Sequence[Box], photo: bool = True) -> str:
    text = _all_text(boxes)
    labels = lambda names: {k for b in boxes for k in [(_split_label(b.text, names) or (None,))[0]] if k}
    hsrp_word = re.search(r"highsecurityregistrationplate|hsrp", text)
    reg = _find_registration(boxes)
    if hsrp_word and len(labels(HSRP_LABELS)) >= 3 and (re.search(r"laser", text) or not _WRONG.search(text)):
        return "hsrp"
    if _WRONG.search(text):
        return "other"
    rc = labels(RC_LABELS)
    title = re.search(r"virtualrc|certificateofregistration|registrationcertificate|mparivahan|regnn|indianunion", text)
    if len(rc) >= 5 and rc & {"chassis_number", "engine_number"} and (title or reg or "registration_number" in rc):
        return "rc"
    if photo and reg and sum(b.conf > 0.6 and len(compact(b.text)) > 2 for b in boxes) <= 12:
        return "hsrp"  # photo of a number plate
    return "other"


def _entry(label: str, v: Optional[Tuple[str, float]], **extra: Any) -> Dict[str, Any]:
    return {"label": label, "value": v[0] if v else None, "confidence": round(float(v[1]), 4) if v else None, "page_index": 0,
            "status": "found" if v else "blank", **extra}


def _ids(got: Dict[str, Tuple[str, float]]) -> None:
    for key in ("chassis_number", "engine_number"):
        if key in got:
            text = re.sub(r"\s+", "", got[key][0]).upper()
            got[key] = (re.sub(r"^([A-Z0-9]{17})[-~](\d{4})$", r"\1~\2", text), got[key][1])


def extract_document(kind: str, boxes: Sequence[Box]) -> Dict[str, Any]:
    got = read_pairs(boxes, RC_LABELS if kind == "rc" else HSRP_LABELS)
    _ids(got)
    if "registration_number" in got:
        n = registration_number(got["registration_number"][0])
        if n:
            got["registration_number"] = (n, got["registration_number"][1])
    if not registration_number(got.get("registration_number", ("",))[0]):
        reg = _find_registration(boxes)
        if reg:
            got["registration_number"] = reg
    if kind == "hsrp":
        codes = [re.sub(r"\s", "", m) for b in boxes for m in _LASER.findall(b.text.upper()) if not registration_number(m)]
        for key, code in zip(("front_laser_code", "rear_laser_code"), dict.fromkeys(codes)):
            got.setdefault(key, (code, 0.85))
        out = {"hsrp_details": {k: _entry(l, got.get(k)) for k, l in _HSRP_TITLES.items()}, "flags": [], "notes": []}
        if not re.search(r"hsrp|highsecurity|laser", _all_text(boxes)) and not codes:
            out["notes"].append("Read from a plate photo. No laser code was readable, so this does not prove that the plate is a genuine HSRP.")
        return out
    for b in boxes:
        if "rc_status" not in got and compact(b.text) in {"active", "inactive", "suspended", "blacklisted", "cancelled", "expired"}:
            got["rc_status"] = (b.text.strip().upper(), b.conf)
    place = split_address(got.get("address", ("",))[0])
    state = re.search(r",\s*([A-Z][a-z]+(?: [A-Z][a-z]+)?)$", got.get("registering_authority", ("",))[0])
    if not place["state"] and state:
        place["state"] = state.group(1)
    details: Dict[str, Any] = {}
    for key, label, _ in RC_LAYOUT:
        if key in place:
            conf = got["address"][1] if "address" in got else 0.0
            details[key] = _entry(label, (place[key], conf) if place[key] else None)
        else:
            details[key] = _entry(label, got.get(key))
    details.update({k: _entry(l, got[k]) for k, l in _EXTRA.items() if k in got})
    return {"rc_details": details, "flags": [], "notes": []}
