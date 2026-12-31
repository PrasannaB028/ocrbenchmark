"""One confidence score and one decision per document, so that callers need no rules of their own."""

from __future__ import annotations

from typing import Any, Dict

from .export import status
from .validate import NEEDED

GROUPS = ("rc_details", "form20_fields", "hsrp_details")
_SAME = {"owner_name": "name", "permanent_address": "address", "permanent_city": "city", "permanent_state": "state",
         "permanent_pincode": "pincode"}
_DECISION = {"complete": "accept", "partial": "check", "review_needed": "check", "error": "reject"}


def summarize(res: Dict[str, Any]) -> Dict[str, Any]:
    """Adds ``decision``, ``confidence`` and, on every field, ``needs_check``."""
    res["decision"] = _DECISION[res["quality"]]
    res["confidence"] = None
    if not res["ok"]:
        return res
    flags = res["flags"]
    failed = {e["field"] for e in res["validation"]["errors"]}
    if "check_insurance_dates" in flags:
        failed |= {"insurance_valid_from", "insurance_valid_upto"}
    if "check_tyres_and_axle_weights" in flags:
        failed |= {k for k in res.get("form20_fields") or {} if k.startswith(("tyres_", "max_axle_weight_"))}
    for group in GROUPS:
        for key, field in (res.get(group) or {}).items():
            other = _SAME.get(key, key)
            field["needs_check"] = (
                status(res, key, field) in ("check", "not_read") or bool({key, other} & failed)
                or any(f.startswith((f"{key}_", "owner_name_" if key == "name" else f"{key}_"))
                       and f.endswith(("_pages", "_unclear", "_unusual", "_header")) for f in flags))
    main = res.get("hsrp_details") or res["rc_details"]
    scores = {k: (main[k]["confidence"] or 0.0) if main[k]["value"] else 0.0 for k in NEEDED[res["document_type"]]}
    lowest = min(scores, key=lambda k: scores[k])
    res["confidence"] = {"score": round(sum(scores.values()) / len(scores), 4), "lowest_score": round(scores[lowest], 4),
                         "lowest_field": lowest}
    return res
