"""Split an address into city (district), state and PIN code, and check that they fit together."""

from __future__ import annotations

import re
from typing import Dict, Optional

from .correct import districts, states

# First digits of the PIN codes used in each state (India Post zones). Puducherry lies inside TN, Kerala and AP zones.
_PIN = {"Tamil Nadu": r"6[0-4]", "Kerala": r"6[7-9]", "Karnataka": r"5[6-9]", "Andhra Pradesh": r"5[1-3]", "Telangana": r"50",
        "Puducherry": r"60[579]|533|673"}


def _find(text: str, names, start: int = 0) -> Optional[str]:
    """Known name nearest to the end of the text."""
    hits = [(m.end(), len(n), n) for n in names for m in re.finditer(rf"\b{re.escape(n)}\b", text[start:], re.I)]
    return max(hits)[2] if hits else None


def split_address(text: Optional[str]) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {"city": None, "state": None, "pincode": None}
    if not text:
        return out
    text = re.sub(r"\s+", " ", text).strip(" .,")
    pin = re.search(r"(?<!\d)([1-9]\d{2})\s?(\d{3})$", text) or re.search(r"(?<!\d)([1-9]\d{2})\s?(\d{3})(?!\d)(?!.*(?<!\d)[1-9]\d{5}(?!\d))", text)
    if pin:
        out["pincode"] = pin.group(1) + pin.group(2)
    before = (text[: pin.start()] if pin else text).rstrip(" .,-")
    # Form 20 and RC both print "... , City State PIN".
    for state in states():
        m = re.search(rf"^(.*?)\W*\b{re.escape(state)}$", before, re.I)
        if m:
            out["state"], before = state, m.group(1).rstrip(" .,-")
            break
    known = _find(before[-40:], [d for d in districts() if out["state"] is None or districts()[d] == out["state"]])
    if known and re.search(rf"\b{re.escape(known)}$", before, re.I):
        out["city"] = known
    else:
        tail = re.search(r"([A-Z][a-z]+(?: [A-Z][a-z]+)?)$", before)  # the city is printed in small letters, the street in capitals
        out["city"] = tail.group(1) if tail else known
    if out["state"] is None and out["city"] in districts():
        out["state"] = districts()[out["city"]]
    return out


def pin_fits_state(pincode: Optional[str], state: Optional[str]) -> bool:
    if not pincode or state not in _PIN:
        return True
    return bool(re.match(_PIN[state], pincode))

