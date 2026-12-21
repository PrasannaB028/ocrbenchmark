"""Local CPU PDF text extraction, page rendering, and image loading."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf as fitz
import numpy as np
from PIL import Image, ImageOps

from .schemas import OCRToken, PagePrediction

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def sort_tokens_reading_order(tokens: List[OCRToken]) -> List[OCRToken]:
    """Sort OCR/PDF tokens top-to-bottom by line band, then left-to-right."""
    if not tokens:
        return []
    heights = [max(1.0, t.bbox_xyxy[3] - t.bbox_xyxy[1]) for t in tokens]
    median_h = float(np.median(heights)) if heights else 12.0
    band = max(4.0, median_h * 0.55)

    def _y_center(tok: OCRToken) -> float:
        return 0.5 * (tok.bbox_xyxy[1] + tok.bbox_xyxy[3])

    ordered_y = sorted(tokens, key=lambda t: (_y_center(t), t.bbox_xyxy[0]))
    lines: List[List[OCRToken]] = []
    for tok in ordered_y:
        yc = _y_center(tok)
        if not lines:
            lines.append([tok])
            continue
        prev_yc = float(np.mean([_y_center(x) for x in lines[-1]]))
        if abs(yc - prev_yc) <= band:
            lines[-1].append(tok)
        else:
            lines.append([tok])

    result: List[OCRToken] = []
    for line in lines:
        line.sort(key=lambda t: (t.bbox_xyxy[0], t.bbox_xyxy[1]))
        result.extend(line)
    return result


def tokens_to_reading_text(tokens: List[OCRToken]) -> str:
    """Join reading-order sorted tokens into line-grouped text."""
    if not tokens:
        return ""
    ordered = sort_tokens_reading_order(tokens)
    heights = [max(1.0, t.bbox_xyxy[3] - t.bbox_xyxy[1]) for t in ordered]
    median_h = float(np.median(heights)) if heights else 12.0
    band = max(4.0, median_h * 0.55)

    lines: List[List[OCRToken]] = []
    for tok in ordered:
        yc = 0.5 * (tok.bbox_xyxy[1] + tok.bbox_xyxy[3])
        if not lines:
            lines.append([tok])
            continue
        prev_yc = float(np.mean([0.5 * (x.bbox_xyxy[1] + x.bbox_xyxy[3]) for x in lines[-1]]))
        if abs(yc - prev_yc) <= band:
            lines[-1].append(tok)
        else:
            lines.append([tok])

    return "\n".join(" ".join(t.text for t in line if t.text.strip()) for line in lines).strip()


def is_native_text_page(page: fitz.Page, min_chars: int = 25) -> Tuple[bool, Dict[str, Any]]:
    """Determine if a PDF page contains genuine selectable digital text."""
    raw_text = page.get_text("text") or ""
    non_ws = "".join(ch for ch in raw_text if not ch.isspace())
    alnum = sum(1 for ch in non_ws if ch.isalnum())
    char_count = len(non_ws)
    alnum_ratio = (alnum / char_count) if char_count > 0 else 0.0

    page_rect = page.rect
    page_area = max(1.0, float(page_rect.width * page_rect.height))
    image_area = 0.0
    for img_info in page.get_images(full=True):
        try:
            for rect in page.get_image_rects(img_info[0]):
                image_area += float(rect.width * rect.height)
        except Exception:
            continue
    image_coverage = min(1.0, image_area / page_area)

    # Guard against scanned PDFs with empty text or invisible/corrupt OCR text overlay
    words = page.get_text("words") or []
    is_native = char_count >= min_chars and alnum_ratio >= 0.45 and len(words) >= 5
    # If >=85% of the page is covered by raster image(s), treat as a scanned page even if
    # an embedded hidden OCR text layer is present (prevents using corrupt scanner OCR layers).
    if image_coverage >= 0.85:
        is_native = False

    meta = {
        "char_count": char_count,
        "word_count": len(words),
        "alnum_ratio": round(alnum_ratio, 4),
        "image_coverage": round(image_coverage, 4),
    }
    return is_native, meta


def extract_native_pdf_pages(
    pdf_path: Path,
    *,
    doc_id: str,
    dpi: int = 200,
    max_pages: Optional[int] = None,
) -> List[PagePrediction]:
    """Extract selectable text & bounding boxes directly from a digital PDF."""
    t0 = time.perf_counter()
    if not pdf_path.exists():
        return [
            PagePrediction(
                doc_id=doc_id,
                page_index=0,
                status="error",
                route_used="native_pdf",
                error_message=f"File not found: {pdf_path}",
            )
        ]

    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:
        return [
            PagePrediction(
                doc_id=doc_id,
                page_index=0,
                status="error",
                route_used="native_pdf",
                error_message=f"Failed to open PDF: {type(exc).__name__}: {exc}",
            )
        ]

    try:
        if doc.needs_pass:
            return [
                PagePrediction(
                    doc_id=doc_id,
                    page_index=0,
                    status="error",
                    route_used="native_pdf",
                    error_message="password_protected_pdf",
                )
            ]
        page_count = len(doc)
        if page_count == 0:
            return [
                PagePrediction(
                    doc_id=doc_id,
                    page_index=0,
                    status="error",
                    route_used="native_pdf",
                    error_message="empty_pdf_zero_pages",
                )
            ]

        scale = dpi / 72.0
        limit = min(page_count, max_pages) if max_pages else page_count
        outputs: List[PagePrediction] = []
        for idx in range(limit):
            p_t0 = time.perf_counter() if idx > 0 else t0
            page = doc[idx]
            is_native, info = is_native_text_page(page)
            width_px = int(round(page.rect.width * scale))
            height_px = int(round(page.rect.height * scale))
            if not is_native:
                outputs.append(
                    PagePrediction(
                        doc_id=doc_id,
                        page_index=idx,
                        status="not_applicable",
                        route_used="native_pdf",
                        image_width=width_px,
                        image_height=height_px,
                        dpi=dpi,
                        e2e_s=time.perf_counter() - p_t0,
                        backend_info={"native_check": info},
                        error_message="no_native_digital_text_layer",
                    )
                )
                continue

            # Extract spans grouped by line for cleaner invoice tokens than isolated words
            text_dict = page.get_text("dict")
            tokens: List[OCRToken] = []
            for block in text_dict.get("blocks", []):
                if block.get("type", 0) != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    line_txt = "".join(s.get("text", "") for s in spans).strip()
                    if not line_txt:
                        continue
                    x0, y0, x1, y1 = [float(v) * scale for v in line["bbox"]]
                    poly = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                    tokens.append(
                        OCRToken(
                            text=line_txt,
                            confidence=1.0,
                            bbox_xyxy=[x0, y0, x1, y1],
                            poly=poly,
                            page_index=idx,
                            source="native_pdf",
                        )
                    )

            ordered = sort_tokens_reading_order(tokens)
            raw_text = tokens_to_reading_text(ordered)
            elapsed = time.perf_counter() - p_t0
            outputs.append(
                PagePrediction(
                    doc_id=doc_id,
                    page_index=idx,
                    status="ok",
                    route_used="native_pdf",
                    raw_text=raw_text,
                    tokens=ordered,
                    image_width=width_px,
                    image_height=height_px,
                    dpi=dpi,
                    model_predict_s=elapsed,
                    e2e_s=elapsed,
                    backend_info={"native_check": info, "engine": "pymupdf"},
                )
            )
        return outputs
    finally:
        doc.close()


def load_document_pages_as_rgb(
    file_path: Path,
    *,
    dpi: int = 200,
    max_pages: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[Dict[str, Any]], Optional[str]]:
    """Load an image or PDF into RGB uint8 numpy arrays with EXIF orientation applied."""
    if not file_path.exists():
        return [], [], f"file_not_found: {file_path}"

    ext = file_path.suffix.lower()
    if ext == ".pdf":
        try:
            doc = fitz.open(str(file_path))
        except Exception as exc:
            return [], [], f"pdf_open_error: {type(exc).__name__}: {exc}"
        try:
            if doc.needs_pass:
                return [], [], "password_protected_pdf"
            if len(doc) == 0:
                return [], [], "empty_pdf_zero_pages"
            limit = min(len(doc), max_pages) if max_pages else len(doc)
            zoom = dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)
            arrays: List[np.ndarray] = []
            metas: List[Dict[str, Any]] = []
            for idx in range(limit):
                t_r0 = time.perf_counter()
                page = doc[idx]
                is_native, native_meta = is_native_text_page(page)
                pix = page.get_pixmap(matrix=mat, alpha=False)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, pix.n
                )
                if pix.n == 1:
                    arr = np.repeat(arr, 3, axis=2)
                elif pix.n == 4:
                    arr = arr[:, :, :3]
                arrays.append(np.ascontiguousarray(arr))
                metas.append(
                    {
                        "page_index": idx,
                        "width": int(pix.width),
                        "height": int(pix.height),
                        "dpi": dpi,
                        "render_s": time.perf_counter() - t_r0,
                        "is_native_text_page": is_native,
                        "native_meta": native_meta,
                    }
                )
            return arrays, metas, None
        finally:
            doc.close()

    if ext in SUPPORTED_IMAGE_EXTS:
        t_r0 = time.perf_counter()
        try:
            with Image.open(file_path) as im:
                im = ImageOps.exif_transpose(im)
                rgb = im.convert("RGB")
                arr = np.ascontiguousarray(np.array(rgb, dtype=np.uint8))
        except Exception as exc:
            return [], [], f"image_decode_error: {type(exc).__name__}: {exc}"
        if arr.size == 0 or arr.shape[0] < 8 or arr.shape[1] < 8:
            return [], [], "invalid_or_tiny_image"
        # Check completely blank image (zero variance)
        if int(arr.max()) == int(arr.min()):
            return [arr], [
                {
                    "page_index": 0,
                    "width": int(arr.shape[1]),
                    "height": int(arr.shape[0]),
                    "dpi": None,
                    "render_s": time.perf_counter() - t_r0,
                    "blank_image": True,
                }
            ], None
        return [arr], [
            {
                "page_index": 0,
                "width": int(arr.shape[1]),
                "height": int(arr.shape[0]),
                "dpi": None,
                "render_s": time.perf_counter() - t_r0,
                "blank_image": False,
            }
        ], None

    return [], [], f"unsupported_file_extension: {ext}"
