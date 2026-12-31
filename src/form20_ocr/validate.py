"""Checks on the extracted values. Every failed check becomes one plain message in ``validation.errors``."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from invoice_ocr.validators import validate_chassis_vin, validate_pan

from .address import pin_fits_state
from .documents import registration_number

NEEDED = {
    "form20": ("name", "address", "city", "state", "pincode", "chassis_number", "engine_number", "maker_name", "model_name"),
    "rc": ("registration_number", "name", "chassis_number", "engine_number"),
    "hsrp": ("registration_number",),
}


def _date(text: Optional[str]) -> Optional[datetime]:
    for fmt in ("%d-%m-%Y", "%d/%m/%Y", "%d-%b-%Y"):
        try:
            return datetime.strptime((text or "").strip(), fmt)
        except ValueError:
            pass
    return None


def validate(res: Dict[str, Any]) -> Dict[str, Any]:
    kind = res["document_type"]
    main = res.get("hsrp_details") if kind == "hsrp" else res.get("rc_details")
    value = lambda k: ((main or {}).get(k) or {}).get("value")
    form = lambda k: ((res.get("form20_fields") or {}).get(k) or {}).get("value")
    errors: List[Dict[str, str]] = []

    def fail(field: str, message: str) -> None:
        errors.append({"field": field, "message": message})

    for k in NEEDED[kind]:
        if not value(k):
            fail(k, f"{main[k]['label']} is missing")
    chassis = (value("chassis_number") or "").split("~")[0]
    if chassis and not (len(chassis) == 17 and validate_chassis_vin(chassis)):
        fail("chassis_number", "Chassis number must be 17 letters and digits, without I, O or Q")
    if value("engine_number") and not re.fullmatch(r"[A-Z0-9*/\-]{5,25}", value("engine_number")):
        fail("engine_number", "Engine number has an unusual format")
    if value("registration_number") and not registration_number(value("registration_number")):
        fail("registration_number", "Registration number has a wrong format")
    if value("pincode") and not pin_fits_state(value("pincode"), value("state")):
        fail("pincode", f"Pincode {value('pincode')} does not belong to {value('state')}")
    if form("temporary_address") and not (form("temporary_city") and form("temporary_pincode")):
        fail("temporary_address", "City or pincode of the temporary address is missing")
    if form("temporary_pincode") and not pin_fits_state(form("temporary_pincode"), form("temporary_state")):
        fail("temporary_pincode", f"Pincode {form('temporary_pincode')} does not belong to {form('temporary_state')}")
    if form("pan_number") and not validate_pan(form("pan_number")):
        fail("pan_number", "PAN must be 5 letters, 4 digits and 1 letter")
    start, end = _date(form("insurance_valid_from")), _date(value("insurance_valid_upto"))
    if start and end and end <= start:
        fail("insurance_valid_upto", "Insurance end date is before its start date")
    return {"valid": not errors, "errors": errors}
