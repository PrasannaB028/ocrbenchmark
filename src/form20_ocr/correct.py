"""Repair typical OCR slips in scanned values, using what each field may contain. Digital PDFs are never altered."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

_TO_DIGIT = str.maketrans("OQDILSBZG", "000115826")
_TO_LETTER = str.maketrans("0158264", "OISBZGA")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@lru_cache(maxsize=1)
def _lexicon() -> Dict[str, List[str]]:
    """Makers, models, colours, insurers, banks and RTOs. Add your own to lexicon.json."""
    return json.loads(Path(__file__).with_name("lexicon.json").read_text(encoding="utf-8"))


def states() -> List[str]:
    return _lexicon()["state"]


@lru_cache(maxsize=1)
def districts() -> Dict[str, str]:
    """District -> state."""
    return {d: s for s, names in _lexicon()["district"].items() for d in names}


def _key(text: str) -> str:
    return re.sub(r"[^A-Z0-9+&]", "", text.upper())


def snap(field: str, text: str) -> str:
    """Use the known spelling when the text differs only by spacing or a slip in the letters, never in the digits."""
    key = _key(text)
    best, score = text, 0.0
    for word in _lexicon().get(field, []):
        k = _key(word)
        if k == key:
            return word
        if re.sub(r"\D", "", k) == re.sub(r"\D", "", key) and "+" * k.count("+") == "+" * key.count("+"):
            r = SequenceMatcher(None, k, key, autojunk=False).ratio()
            if r > score:
                best, score = word, r
    enough = 0.85 if field == "vehicle_class" else 0.92  # very short list of possible values
    return best if score >= enough and len(key) >= 8 else text


def find_bank(text: str) -> Optional[str]:
    """Financier name inside a badly printed line, matched against the known banks."""
    line = _key(text)
    found: Dict[str, float] = {}
    for name in _lexicon()["financier"]:
        k = _key(name)
        for i in range(0, max(1, len(line) - len(k) + 3)):
            part = line[i : i + len(k)]
            if len(part) < len(k) - 2 or len(set(part) & set(k)) < 0.6 * len(set(k)):
                continue
            r = SequenceMatcher(None, part, k, autojunk=False).ratio()
            if r > max(0.84, found.get(name, 0.0)):
                found[name] = r
    if not found:
        return None
    top = max(found.values())
    exact = [n for n, r in found.items() if r == 1.0]
    if exact:
        return max(exact, key=len)
    best = max((n for n, r in found.items() if r > top - 0.03), key=lambda n: (len(n), found[n]))
    rivals = [r for n, r in found.items() if n.split()[0] != best.split()[0]]
    if top < 0.95 and rivals and max(rivals) > found[best] - 0.06:
        return None  # two lenders fit about equally well: do not guess
    return best


def _month(text: str) -> str:
    m = re.search(r"([A-Za-z0-9]{3})\W{0,3}((?:19|20)\d\d)", text)
    if not m:
        return text
    name = max(_MONTHS, key=lambda n: SequenceMatcher(None, n.lower(), m.group(1).lower()).ratio())
    return f"{name}-{m.group(2)}"


def _fix_dates(text: str) -> str:
    """ "26-Deo-2026", "27. Dec-2029" -> the month name it must be."""
    def fix(m: "re.Match[str]") -> str:
        name = _month(f"{m.group(2)}-{m.group(3)}")
        near = SequenceMatcher(None, name[:3].lower(), m.group(2).lower()).ratio() > 0.6
        return f"{m.group(1)}-{name}" if near else m.group()

    return re.sub(r"\b(\d{1,2})\s?[-.,_=~ ]\s?([A-Za-z0-9]{3})\s?[-.,_=~ ]\s?(20\d\d)\b", fix, text)


def _address(text: str) -> str:
    """Every address ends "District State PIN": repair the state and district names, never the street."""
    text = re.sub(r"(\d)[oO](?=\d)", r"\g<1>0", text)
    m = re.match(r"^(.*?)([A-Z][a-z]+(?: [A-Z][a-z]+)?)(\W+)([A-Z][a-z]+(?: [A-Z][a-z]{2,4})?)(\W+\d{6})$", text)
    if not m:
        return text
    options = [(m.group(2), m.group(4))]
    if " " in m.group(2):  # "Karur Tamil" + "Nadu" can also be split as "Karur" + "Tamil Nadu"
        first, second = m.group(2).split(" ")
        options.append((first, f"{second} {m.group(4)}"))
    near = lambda word, known: max(((SequenceMatcher(None, word.lower(), k.lower(), autojunk=False).ratio(), k) for k in known))
    lex = _lexicon()
    (score, state), district = max((near(s, lex["state"]), d) for d, s in options)
    if score < 0.75:
        return text
    d_score, name = near(district, districts())
    return f"{m.group(1)}{name if d_score >= 0.75 else district} {state}{m.group(5)}"


def _pan(text: str) -> str:
    c = re.sub(r"[^A-Z0-9]", "", text.upper())
    return c[:5].translate(_TO_LETTER) + c[5:9].translate(_TO_DIGIT) + c[9:].translate(_TO_LETTER) if len(c) == 10 else text


def correct(field: str, text: Optional[str]) -> Optional[str]:
    if not text:
        return text
    text = re.sub(r"[^\x20-\x7e]", " ", text.replace("’", "'").replace("，", ",").replace("（", "(").replace("）", ")"))
    text = re.sub(r"\s+", " ", text).strip(" :;|'\"`_*~")
    text = re.sub(r"(?<=[a-z])U(?=[a-z])", "u", text)
    if field in {"dealer", "nominee_name", "nominee_relationship", "maker_name", "vehicle_class"}:
        text = re.sub(r"^\W*(?:\d\s+)?(?=[A-Za-z])", "", text)  # stamp or photo edge read as a character
    if field == "dealer":
        text = re.sub(r"^M\s?[/I1l]?\s?S\s", "M/S ", text)
    if field in {"cylinders", "seating_capacity", "unladen_weight", "gross_vehicle_weight"}:
        return re.sub(r"\D", "", text.upper().translate(_TO_DIGIT)) or None
    if field in {"horse_power", "cubic_capacity"}:
        m = re.search(r"\d+\s?[.,]\s?\d{1,2}", text)
        return re.sub(r"\s", "", m.group()).replace(",", ".") if m else text
    if field == "manufacture_month":
        return _month(text)
    if field == "pan_number":
        return _pan(text)
    if field == "ac_fitted":
        return "NO" if text.upper().startswith("N") else "YES"
    if field == "vehicle_condition" and re.fullmatch(r"\W*N.W\W*", text, re.I):
        return "NEW"
    if field == "ownership_type" and re.match(r"INDIV", text, re.I):
        return "INDIVIDUAL"
    if field == "model_name":
        text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    if field == "insurance":
        text = re.sub(r"\bC\w{0,9}\s+No(?=\W{0,2}-)", "Covernote No", text)
        text = _fix_dates(re.sub(r"\bV\w{1,4}(?=\s+From)", "Valid", text))
        text = re.sub(r"(?<=20\d\d) T\w (?=\d)", " To ", text)
        company, sep, rest = text.partition("Covernote")
        name = company.rstrip(" .,_")
        known = snap("insurance_company", name)
        return (known.rstrip(" .") + company[len(name):] if known != name else company) + sep + rest
    if field == "manufactured_location" and re.search(r"manuf.*india", text, re.I):
        return "Manufactured in India"
    if field == "relation":
        return re.sub(r"^\W*([SWDC])\s*[/|I1l]\s*[O0Q]\s*[:.;\-]?\s*", lambda m: m.group(1).upper() + "/O: ", text, flags=re.I)
    if field in {"permanent_address", "temporary_address"}:
        return _address(text)
    if field.startswith(("tyres_", "trailer_tyres_")):
        return re.sub(r"(?<=\d)\s?[I1l]T\b", " LT", text.upper())
    if field.startswith(("max_axle_", "trailer_max_axle_", "gross_weight_")):
        return re.sub(r"[^\d.]", "", text.upper().translate(_TO_DIGIT)) or None
    return snap(field, text)
