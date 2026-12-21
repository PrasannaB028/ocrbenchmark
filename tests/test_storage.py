"""Result storage: JSON + Markdown files, index, and safe lookup."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from invoice_ocr.storage import ResultStore, new_result_id, render_markdown


def _rec() -> dict:
    return {
        "result_id": new_result_id(),
        "processed_at": "2026-12-21T10:00:00",
        "file_name": "sample|invoice.jpg",
        "status": "ok",
        "quality": "partial",
        "route": "ocr",
        "missing_core_fields": ["pan_number"],
        "fields": {
            "customer_name": {"label": "Customer Name (Full)", "value": "PRIYA T M", "confidence": 0.98, "format_valid": None},
            "pan_number": {"label": "PAN Number", "value": None, "confidence": None, "format_valid": None},
        },
        "other_fields": {"invoice_number": "INV-1", "gross_total": None},
        "line_items": [{"row_index": 0, "description": "CAR", "line_total": "100.00"}],
        "validation": {"flags": [], "header_math_passed": None},
        "timings": {"pipeline_s": 1.2, "total_s": 1.3},
        "pages": [{"page_index": 0, "status": "ok", "token_count": 3, "raw_text": "SOLD TO PRIYA"}],
    }


class StorageTests(unittest.TestCase):
    def test_save_writes_json_md_and_index(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            store = ResultStore(Path(d))
            rec = _rec()
            paths = store.save(rec)
            self.assertEqual(json.loads(Path(paths["json"]).read_text(encoding="utf-8"))["file_name"], "sample|invoice.jpg")
            md = Path(paths["md"]).read_text(encoding="utf-8")
            self.assertIn("PRIYA T M", md)
            self.assertIn("sample\\|invoice.jpg", md)  # pipe escaped for markdown tables
            self.assertIn("SOLD TO PRIYA", md)
            listed = store.list()
            self.assertEqual(listed[0]["result_id"], rec["result_id"])
            self.assertEqual(listed[0]["customer_name"], "PRIYA T M")
            self.assertIsNotNone(store.path_for(rec["result_id"], "md"))

    def test_path_for_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            store = ResultStore(Path(d))
            self.assertIsNone(store.path_for("../../etc/passwd", "json"))
            self.assertIsNone(store.path_for(new_result_id(), "exe"))

    def test_markdown_handles_errors(self) -> None:
        md = render_markdown({"result_id": "x", "file_name": "a.pdf", "status": "error", "error": "corrupt pdf"})
        self.assertIn("corrupt pdf", md)


if __name__ == "__main__":
    unittest.main()
