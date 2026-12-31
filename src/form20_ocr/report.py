"""One offline HTML page: benchmark figures and every form's keys and values. Contains customer data; keep it local."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .export import status


def write_report(bench: Dict[str, Any], results: List[Dict[str, Any]], path: Path) -> None:
    files = []
    for r in results:
        groups = [[[f.get("number", ""), f["label"], f["value"], status(r, k, f)] for k, f in (r.get(g) or {}).items()]
                  for g in ("rc_details", "form20_fields", "hsrp_details")]
        files.append({"n": r["file_name"], "q": r["quality"], "r": r.get("route", ""), "t": r.get("time_s"),
                      "m": [*(r.get("notes") or []), *([r["error"]] if r.get("error") else []),
                            *(e["message"] for e in (r.get("validation") or {}).get("errors", []))], "g": groups})
    forms = [r for r in results if r.get("form20_fields") and not any(n.startswith("same file as") for n in r["notes"])]
    labels: Dict[str, List[Any]] = {}
    for r in forms:
        for k, f in r["form20_fields"].items():
            row = labels.setdefault(k, [f.get("number", ""), f["label"], 0, 0, 0])
            s = status(r, k, f)
            row[2] += s == "found"
            row[3] += s == "check"
            row[4] += s == "not_read"
    fields = [[*v, (bench.get("field_accuracy") or {}).get(k, {})] for k, v in labels.items()]
    data = json.dumps({"b": bench, "files": files, "fields": fields, "forms": len(forms)}, ensure_ascii=False).replace("</", "<\\/")
    page = (Path(__file__).with_name("static") / "report.html").read_text(encoding="utf-8")
    path.write_text(page.replace("/*DATA*/null", data, 1), encoding="utf-8")
