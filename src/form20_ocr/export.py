"""Results as one CSV row per form."""

from __future__ import annotations

import csv
import io
import re
from typing import Any, Dict, Iterable, List


GROUPS = {"rc_details": "RC details", "form20_fields": "Form 20", "hsrp_details": "HSRP"}


def _cell(v: str) -> str:
    """Excel rounds numbers beyond 15 digits (policy numbers) and may run text starting with = + @ as a formula."""
    return f'="{v}"' if re.fullmatch(r"\d{12,}", v) else ("'" + v if v[:1] in ("=", "+", "@") else v)


def _all_fields(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Every field that occurs in any result (a few exist only on digital forms)."""
    out: Dict[str, Dict[str, Any]] = {g: {} for g in GROUPS}
    for r in rows:
        for g in out:
            for k, f in (r.get(g) or {}).items():
                out[g].setdefault(k, f)
    return out


def status(res: Dict[str, Any], key: str, field: Dict[str, Any]) -> str:
    """One word per value: found, check, not_read (should be there), blank (nothing printed), not_in_form20."""
    if field.get("status") == "not_in_form20":
        return "not_in_form20"
    names = {f.split("_", n)[-1] for f in res.get("flags") or [] for p, n in (("not_read_", 2), ("low_confidence_", 2), ("check_", 1))
             if f.startswith(p)}
    alias = {"name": "owner_name", "relation_name": "relation", "address": "permanent_address", "fuel_type": "fuel",
             "color": "colour", "gvw": "gross_vehicle_weight", "seat_capacity": "seating_capacity"}
    marked = key in names or alias.get(key) in names or key in {k for k, a in alias.items() if a in names}
    return ("check" if marked else "found") if field["value"] else ("not_read" if marked else "blank")


def key_values(results: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """{file: {"RC details": {key: value}, "Form 20": {"1 Full name...": value}}} with blanks as null."""
    return {r["file_name"]: {
        section: {f"{f.get('number', '')} {f['label']}".strip(): f["value"] for f in r[g].values()}
        for g, section in GROUPS.items() if r.get(g)
    } for r in results if any(r.get(g) for g in GROUPS)}


def to_key_value_csv(results: Iterable[Dict[str, Any]]) -> str:
    """One line per value: file, section, item number, key, value, status, confidence."""
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["File", "Section", "No.", "Key", "Value", "Status", "Confidence"])
    for r in results:
        for g, section in GROUPS.items():
            for k, f in (r.get(g) or {}).items():
                w.writerow([r["file_name"], section, f.get("number", ""), f["label"], _cell(f["value"] or ""), status(r, k, f),
                            "" if f["value"] is None or f["confidence"] is None else f["confidence"]])
    return "\ufeff" + out.getvalue()


def to_csv(results: Iterable[Dict[str, Any]]) -> str:
    rows = list(results)
    sample = _all_fields(rows)
    cols = [(g, k, f"{GROUPS[g]}: {f['number'] + ' ' if f.get('number') else ''}{f['label']}")
            for g in GROUPS for k, f in sample[g].items()
            if g == "form20_fields" or f["status"] != "not_in_form20"]
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["File", "Document", "Quality", "Confidence", "Check these", "Notes", "Seconds", *[c[2] for c in cols]])
    for r in rows:
        line: List[Any] = [r.get("file_name"), r.get("document_type"), r.get("quality"), (r.get("confidence") or {}).get("score", ""), ", ".join(r.get("flags") or []),
                           "; ".join([*(r.get("notes") or []), *([r["error"]] if r.get("error") else []),
                                      *(e["message"] for e in (r.get("validation") or {}).get("errors", []))]), r.get("time_s")]
        for group, key, _ in cols:
            v = ((r.get(group) or {}).get(key) or {}).get("value") or ""
            line.append(_cell(v))
        w.writerow(line)
    return "\ufeff" + out.getvalue()
