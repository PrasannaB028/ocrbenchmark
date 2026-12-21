"""Typed schemas for manifest, predictions, extracted invoice fields, and validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class OCRToken:
    """Single recognized text span with bounding geometry and confidence."""

    text: str
    confidence: float
    bbox_xyxy: List[float]  # [x1, y1, x2, y2] in page image pixels
    poly: List[List[float]]  # [[x, y], ...]
    page_index: int = 0
    source: str = "ocr"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TablePrediction:
    """Extracted table structure and cell grid."""

    html: str
    grid: List[List[str]]
    bbox_xyxy: Optional[List[float]] = None
    page_index: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PagePrediction:
    """Standardized output of an adapter for a single page."""

    doc_id: str
    page_index: int
    status: str  # "ok" | "error" | "timeout" | "oom" | "unsupported" | "not_applicable"
    route_used: str
    raw_text: str = ""
    tokens: List[OCRToken] = field(default_factory=list)
    tables: List[TablePrediction] = field(default_factory=list)
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    dpi: Optional[int] = None
    render_s: float = 0.0
    preprocess_s: float = 0.0
    model_predict_s: float = 0.0
    e2e_s: float = 0.0
    peak_rss_mb: float = 0.0
    cpu_percent: float = 0.0
    backend_info: Dict[str, Any] = field(default_factory=dict)
    raw_output_path: Optional[str] = None
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["tokens"] = [t.to_dict() for t in self.tokens]
        data["tables"] = [t.to_dict() for t in self.tables]
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PagePrediction":
        tokens = [OCRToken(**t) for t in data.get("tokens", [])]
        tables = [TablePrediction(**t) for t in data.get("tables", [])]
        payload = {**data, "tokens": tokens, "tables": tables}
        return cls(**payload)


@dataclass
class FieldEvidence:
    """Extracted scalar field with provenance."""

    value: Optional[str]
    raw_text: Optional[str] = None
    confidence: Optional[float] = None
    page_index: Optional[int] = None
    source_tokens: List[int] = field(default_factory=list)
    method: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LineItem:
    """Extracted invoice line item with cell/token provenance."""

    row_index: int
    hsn_sac: Optional[str] = None
    description: Optional[str] = None
    sku: Optional[str] = None
    quantity: Optional[str] = None
    uom: Optional[str] = None
    unit_rate: Optional[str] = None
    discount: Optional[str] = None
    taxable_amount: Optional[str] = None
    cgst_amount: Optional[str] = None
    sgst_amount: Optional[str] = None
    igst_amount: Optional[str] = None
    tax_rate: Optional[str] = None
    line_total: Optional[str] = None
    page_index: int = 0
    source_tokens: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentRecord:
    """Entry from data/private/manifest.jsonl or smoke manifest."""

    doc_id: str
    file_path: str
    doc_type: str  # digital_pdf | scanned_pdf | phone_photo | receipt | handwritten | mixed | negative
    supplier_group: str
    split: str  # dev | test | smoke | robustness
    language: str = "en"
    quality_tags: List[str] = field(default_factory=list)
    truth_path: Optional[str] = None
    is_synthetic: bool = False
    expected_status: str = "ok"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
