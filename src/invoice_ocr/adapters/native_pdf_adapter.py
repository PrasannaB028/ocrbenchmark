"""Native digital PDF text & coordinate extraction adapter."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional

import psutil

from ..pdf_native import extract_native_pdf_pages
from ..schemas import DocumentRecord, PagePrediction
from .base import BaseOCRAdapter


class NativePDFAdapter(BaseOCRAdapter):
    """Extracts selectable text & line coordinates directly from digital PDFs."""

    def initialize(self) -> None:
        t0 = time.perf_counter()
        self.model_names_used = ["pymupdf_native_pdf"]
        self.runtime_info = {"backend": "pymupdf", "device": "cpu"}
        self.startup_s = time.perf_counter() - t0

    def predict_document(
        self,
        record: DocumentRecord,
        *,
        raw_output_dir: Optional[Path] = None,
        max_pages: Optional[int] = None,
    ) -> List[PagePrediction]:
        path = Path(record.file_path)
        proc = psutil.Process()
        if path.suffix.lower() != ".pdf":
            return [
                PagePrediction(
                    doc_id=record.doc_id,
                    page_index=0,
                    status="not_applicable",
                    route_used=self.spec.config_id,
                    backend_info=self.runtime_info,
                    error_message=f"non_pdf_input:{path.suffix.lower()}",
                )
            ]

        pages = extract_native_pdf_pages(
            path,
            doc_id=record.doc_id,
            dpi=self.spec.dpi,
            max_pages=max_pages,
        )
        rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
        for p in pages:
            p.route_used = self.spec.config_id
            p.peak_rss_mb = round(rss_mb, 2)
            if raw_output_dir is not None:
                raw_output_dir.mkdir(parents=True, exist_ok=True)
                out_file = raw_output_dir / f"{record.doc_id}_p{p.page_index}.json"
                out_file.write_text(
                    json.dumps(p.to_dict(), indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                p.raw_output_path = str(out_file)
        return pages
