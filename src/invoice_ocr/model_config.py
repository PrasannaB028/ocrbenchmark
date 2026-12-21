"""The single production model configuration and its adapter factory.

``hybrid_intel_fast``:
  * digital PDFs  -> embedded text via PyMuPDF (no OCR, ~0.1 s)
  * images / scans -> PP-OCRv6_tiny_det + PP-OCRv6_tiny_rec, page-orientation classifier
                      (PP-LCNet_x1_0_doc_ori), conservative deskew + CLAHE, 150 DPI render,
                      det side limit 896, recognition batch 6, oneDNN on CPU.

Chosen from a benchmark of ~35 CPU configurations on 28 hand-verified real dealer invoices and
354 production invoices: best accuracy that stays inside a ~3.5 s per-document budget.
"""

from __future__ import annotations

from .adapters.base import ModelConfigSpec
from .adapters.hybrid_adapter import HybridFastRouterAdapter

MODEL_ID = "hybrid_intel_fast"
MODEL_FILES = ("PP-OCRv6_tiny_det", "PP-OCRv6_tiny_rec", "PP-LCNet_x1_0_doc_ori")


def production_spec(cpu_threads: int = 1) -> ModelConfigSpec:
    return ModelConfigSpec(
        config_id=MODEL_ID,
        adapter_type="hybrid",
        description="Native-PDF fast path + PP-OCRv6 tiny OCR (doc orientation, deskew/CLAHE, rec_batch=6)",
        text_detection_model_name="PP-OCRv6_tiny_det",
        text_recognition_model_name="PP-OCRv6_tiny_rec",
        use_doc_orientation_classify=True,
        use_textline_orientation=False,
        preprocess_mode="deskew_clahe",
        enable_mkldnn=True,
        cpu_threads=cpu_threads,
        dpi=150,
        text_det_limit_side_len=896,
        text_det_limit_type="max",
        text_recognition_batch_size=6,
    )


def create_production_adapter(cpu_threads: int = 1, *, offline: bool = True) -> HybridFastRouterAdapter:
    spec = production_spec(cpu_threads)
    primary = ModelConfigSpec(
        config_id=f"{MODEL_ID}_ocr",
        adapter_type="paddle_ocr",
        text_detection_model_name=spec.text_detection_model_name,
        text_recognition_model_name=spec.text_recognition_model_name,
        use_doc_orientation_classify=spec.use_doc_orientation_classify,
        use_doc_unwarping=False,
        use_textline_orientation=spec.use_textline_orientation,
        preprocess_mode=spec.preprocess_mode,
        text_det_limit_side_len=spec.text_det_limit_side_len,
        text_det_limit_type=spec.text_det_limit_type,
        text_recognition_batch_size=spec.text_recognition_batch_size,
        enable_mkldnn=spec.enable_mkldnn,
        cpu_threads=cpu_threads,
        dpi=spec.dpi,
    )
    return HybridFastRouterAdapter(spec, primary_spec=primary, fallback_spec=None, offline=offline)
