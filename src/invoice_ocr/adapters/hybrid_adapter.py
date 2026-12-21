"""Fast CPU routing adapter: native PDF fast path -> fast OCR -> accurate fallback."""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..extractor import extract_invoice_fields
from ..schemas import DocumentRecord, PagePrediction
from ..validators import validate_invoice_extraction
from .base import BaseOCRAdapter, ModelConfigSpec
from .native_pdf_adapter import NativePDFAdapter
from .paddle_ocr_adapter import PaddleOCRAdapter


def _native_check(p: PagePrediction) -> Dict[str, Any]:
    return ((p.backend_info or {}).get("native_check") or {})


def native_route_accepts(native_pages: List[PagePrediction]) -> bool:
    """True when a PDF's embedded text is usable, so OCR can be skipped.

    Accepts all-native PDFs, and PDFs whose first page is native (>=200 chars) followed only by
    trailing image-only pages that are blank or near-blank (e.g. signature / stamp scans).
    """
    if not native_pages:
        return False
    if all(p.status == "ok" for p in native_pages):
        return True
    ok_chars = sum(int(_native_check(p).get("char_count", 0)) for p in native_pages if p.status == "ok")
    if native_pages[0].status != "ok" or ok_chars < 200:
        return False
    for p in native_pages[1:]:
        if p.status == "ok":
            continue
        if p.status != "not_applicable":
            return False
        chars = int(_native_check(p).get("char_count", 0))
        coverage = float(_native_check(p).get("image_coverage", 1.0))
        if not (chars == 0 or (chars <= 120 and coverage < 0.15)):
            return False
    return True


class HybridFastRouterAdapter(BaseOCRAdapter):
    """Routes native digital PDFs to PyMuPDF (~10ms), images/scans to fast CPU OCR,
    and optionally escalates low-confidence or arithmetic-failing pages to an accurate fallback."""

    def __init__(
        self,
        spec: ModelConfigSpec,
        *,
        primary_spec: ModelConfigSpec,
        fallback_spec: Optional[ModelConfigSpec] = None,
        min_mean_conf: float = 0.88,
        offline: bool = False,
    ) -> None:
        super().__init__(spec, offline=offline)
        self.native = NativePDFAdapter(
            ModelConfigSpec(config_id="native_pdf", adapter_type="native_pdf", dpi=spec.dpi),
            offline=offline,
        )
        self.primary = PaddleOCRAdapter(primary_spec, offline=offline)
        self.fallback = (
            PaddleOCRAdapter(fallback_spec, offline=offline)
            if fallback_spec is not None
            else None
        )
        self.min_mean_conf = min_mean_conf

    def initialize(self) -> None:
        t0 = time.perf_counter()
        self.native.initialize()
        self.primary.initialize()
        if self.fallback is not None:
            self.fallback.initialize()
        self.startup_s = time.perf_counter() - t0
        self.model_names_used = list(
            dict.fromkeys(
                self.native.model_names_used
                + self.primary.model_names_used
                + (self.fallback.model_names_used if self.fallback else [])
            )
        )
        self.runtime_info = {
            "primary": self.primary.runtime_info,
            "fallback": self.fallback.runtime_info if self.fallback else None,
            "min_mean_conf": self.min_mean_conf,
        }

    def _needs_escalation(self, pages: List[PagePrediction]) -> bool:
        if any(p.status != "ok" for p in pages):
            return False
        confs = [t.confidence for p in pages for t in p.tokens]
        if not confs:
            return False
        if statistics.mean(confs) < self.min_mean_conf:
            return True
        extracted = extract_invoice_fields(pages)
        val = validate_invoice_extraction(extracted["fields"], extracted["line_items"])
        return not val["arithmetic_valid"]

    def predict_document(
        self,
        record: DocumentRecord,
        *,
        raw_output_dir: Optional[Path] = None,
        max_pages: Optional[int] = None,
    ) -> List[PagePrediction]:
        path = Path(record.file_path)
        if path.suffix.lower() == ".pdf":
            native_pages = self.native.predict_document(
                record,
                raw_output_dir=raw_output_dir,
                max_pages=max_pages,
            )
            if native_route_accepts(native_pages):
                for p in native_pages:
                    if p.status == "ok":
                        p.route_used = f"{self.spec.config_id}->native_pdf"
                return native_pages
            # Error (corrupt/password) stays error; not_applicable (scanned PDF) goes to OCR
            if native_pages and any(p.status == "error" for p in native_pages):
                return native_pages

        primary_pages = self.primary.predict_document(
            record,
            raw_output_dir=raw_output_dir,
            max_pages=max_pages,
        )
        for p in primary_pages:
            p.route_used = f"{self.spec.config_id}->{self.primary.spec.config_id}"

        if self.fallback is not None and self._needs_escalation(primary_pages):
            fb_pages = self.fallback.predict_document(
                record,
                raw_output_dir=raw_output_dir,
                max_pages=max_pages,
            )
            for p, p_prim in zip(fb_pages, primary_pages):
                p.route_used = f"{self.spec.config_id}->{self.fallback.spec.config_id}(escalated)"
                p.e2e_s = round(p.e2e_s + p_prim.e2e_s, 6)
            return fb_pages

        return primary_pages

    def close(self) -> None:
        self.primary.close()
        if self.fallback is not None:
            self.fallback.close()
