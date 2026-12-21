"""Persist every extraction as a full JSON record + a human-readable Markdown report.

Layout (under ``OCR_RESULTS_DIR``, default ``./results``)::

    results/
      index.jsonl                      one summary line per stored result (newest last)
      2026-12-21/
        20261221-143005-a1b2c3d4.json  full machine-readable record
        20261221-143005-a1b2c3d4.md    human-readable report

Original uploaded files are NOT stored (only the extracted data).
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

_ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{8}$")


def new_result_id(now: Optional[datetime] = None) -> str:
    now = now or datetime.now()
    return f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"


def _md_escape(v: Any) -> str:
    if v is None or v == "":
        return "—"
    return str(v).replace("|", "\\|").replace("\n", " ")


def _table(headers: List[str], rows: Iterable[List[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(_md_escape(c) for c in r) + " |")
    return "\n".join(out)


def render_markdown(rec: Dict[str, Any]) -> str:
    """Readable report of one extraction record."""
    t = rec.get("timings", {})
    lines: List[str] = [
        f"# Invoice extraction — {_md_escape(rec.get('file_name'))}",
        "",
        _table(
            ["Item", "Value"],
            [
                ["Result ID", rec.get("result_id")],
                ["Processed at", rec.get("processed_at")],
                ["Status", rec.get("status")],
                ["Quality", rec.get("quality")],
                ["Missing core fields", ", ".join(rec.get("missing_core_fields") or []) or "none"],
                ["Route", rec.get("route_detail") or rec.get("route")],
                ["Pages", rec.get("page_count")],
                ["Mean OCR confidence", rec.get("mean_ocr_confidence")],
                ["Total time (s)", t.get("total_s")],
                ["Model", rec.get("model")],
            ],
        ),
        "",
    ]
    if rec.get("error"):
        lines += [f"> **Error:** {_md_escape(rec['error'])}", ""]

    lines += ["## Customer & vehicle fields", ""]
    lines.append(
        _table(
            ["Field", "Value", "Confidence", "Format check", "Method"],
            [
                [f.get("label", k), f.get("value"), f.get("confidence"),
                 {True: "valid", False: "INVALID", None: "—"}.get(f.get("format_valid")), f.get("method")]
                for k, f in (rec.get("fields") or {}).items()
            ],
        )
    )
    lines.append("")

    other = {k: v for k, v in (rec.get("other_fields") or {}).items() if v not in (None, "")}
    lines += ["## Invoice / tax fields", ""]
    lines.append(_table(["Field", "Value"], [[k, v] for k, v in other.items()]) if other else "_None found._")
    lines.append("")

    items = rec.get("line_items") or []
    lines += ["## Line items", ""]
    if items:
        cols = ["row_index", "description", "hsn_sac", "quantity", "unit_rate", "taxable_amount", "tax_rate", "line_total"]
        lines.append(_table(cols, [[it.get(c) for c in cols] for it in items]))
    else:
        lines.append("_None found._")
    lines.append("")

    v = rec.get("validation") or {}
    if v:
        lines += ["## Validation", ""]
        lines.append(
            _table(
                ["Check", "Result"],
                [
                    ["Supplier GSTIN", json.dumps(v.get("supplier_gstin"))],
                    ["Buyer GSTIN", json.dumps(v.get("buyer_gstin"))],
                    ["Header arithmetic", v.get("header_math_passed")],
                    ["Line arithmetic", f"{v.get('line_math_passed')}/{v.get('line_math_checked')}"],
                    ["Flags", ", ".join(v.get("flags") or []) or "none"],
                ],
            )
        )
        lines.append("")

    lines += ["## Timings (seconds)", "", _table(["Stage", "Seconds"], [[k, val] for k, val in t.items()]), ""]

    for p in rec.get("pages") or []:
        lines += [f"## OCR text — page {p.get('page_index', 0) + 1} ({p.get('status')}, {p.get('token_count')} tokens)", ""]
        lines += ["```text", (p.get("raw_text") or "").strip(), "```", ""]
    return "\n".join(lines)


class ResultStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def save(self, rec: Dict[str, Any]) -> Dict[str, str]:
        rid = rec["result_id"]
        day = self.root / f"{rid[:4]}-{rid[4:6]}-{rid[6:8]}"
        day.mkdir(parents=True, exist_ok=True)
        jpath, mpath = day / f"{rid}.json", day / f"{rid}.md"
        jpath.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        mpath.write_text(render_markdown(rec), encoding="utf-8")
        summary = {
            "result_id": rid,
            "processed_at": rec.get("processed_at"),
            "file_name": rec.get("file_name"),
            "status": rec.get("status"),
            "quality": rec.get("quality"),
            "route": rec.get("route"),
            "total_s": (rec.get("timings") or {}).get("total_s"),
            "customer_name": ((rec.get("fields") or {}).get("customer_name") or {}).get("value"),
            "vehicle_make_model": ((rec.get("fields") or {}).get("vehicle_make_model") or {}).get("value"),
        }
        with self._lock, (self.root / "index.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary, ensure_ascii=False) + "\n")
        return {"json": str(jpath), "md": str(mpath)}

    def list(self, limit: int = 100) -> List[Dict[str, Any]]:
        idx = self.root / "index.jsonl"
        if not idx.exists():
            return []
        rows = [json.loads(l) for l in idx.read_text(encoding="utf-8").splitlines() if l.strip()]
        return list(reversed(rows))[:limit]

    def path_for(self, result_id: str, ext: str) -> Optional[Path]:
        if not _ID_RE.match(result_id) or ext not in {"json", "md"}:
            return None  # rejects path traversal and anything that is not a result id
        p = self.root / f"{result_id[:4]}-{result_id[4:6]}-{result_id[6:8]}" / f"{result_id}.{ext}"
        return p if p.exists() else None
