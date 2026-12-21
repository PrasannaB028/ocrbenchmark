"""Document readers: native PDF text, PaddleOCR on images, and the hybrid router."""

from .base import BaseOCRAdapter, ModelConfigSpec
from .hybrid_adapter import HybridFastRouterAdapter, native_route_accepts
from .native_pdf_adapter import NativePDFAdapter
from .paddle_ocr_adapter import PaddleOCRAdapter

__all__ = [
    "BaseOCRAdapter",
    "HybridFastRouterAdapter",
    "ModelConfigSpec",
    "NativePDFAdapter",
    "PaddleOCRAdapter",
    "native_route_accepts",
]
