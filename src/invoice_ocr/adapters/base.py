"""Adapter base types and explicit CPU benchmark configurations."""

from __future__ import annotations

import abc
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..schemas import DocumentRecord, PagePrediction


@dataclass(frozen=True)
class ModelConfigSpec:
    """Explicit specification of a benchmarked OCR/extraction configuration."""

    config_id: str
    adapter_type: str  # "native_pdf" | "paddle_ocr" | "pp_structurev3" | "hybrid" | "unsupported"
    description: str = ""
    text_detection_model_name: Optional[str] = None
    text_recognition_model_name: Optional[str] = None
    use_doc_orientation_classify: bool = False
    use_doc_unwarping: bool = False
    use_textline_orientation: bool = False
    use_table_recognition: bool = False
    engine: Optional[str] = None  # None -> default paddle_static
    enable_mkldnn: bool = True
    cpu_threads: int = 6
    dpi: int = 200
    preprocess_mode: str = "none"  # "none" | "deskew_clahe"
    tiled: bool = False
    tile_rows: int = 2
    tile_cols: int = 1
    text_det_limit_side_len: Optional[int] = None
    text_det_limit_type: Optional[str] = None
    text_recognition_batch_size: Optional[int] = None
    fallback_config_id: Optional[str] = None
    unsupported_reason: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaseOCRAdapter(abc.ABC):
    """Base interface for all document OCR / extraction adapters."""

    def __init__(self, spec: ModelConfigSpec, *, offline: bool = False) -> None:
        self.spec = spec
        self.offline = offline
        self.startup_s: float = 0.0
        self.model_names_used: List[str] = []
        self.runtime_info: Dict[str, Any] = {}

    @abc.abstractmethod
    def initialize(self) -> None:
        """Load local model weights and verify CPU runtime."""

    @abc.abstractmethod
    def predict_document(
        self,
        record: DocumentRecord,
        *,
        raw_output_dir: Optional[Path] = None,
        max_pages: Optional[int] = None,
    ) -> List[PagePrediction]:
        """Run prediction on all pages of a document."""

    def close(self) -> None:
        """Release model resources."""
        return None
