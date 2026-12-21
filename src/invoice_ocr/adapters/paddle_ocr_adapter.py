"""PaddleOCR v3.8.0 CPU adapter with strict device enforcement and timing instrumentation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import psutil

from ..env_guard import assert_paddle_cpu_runtime, enforce_cpu_env
from ..pdf_native import (
    load_document_pages_as_rgb,
    sort_tokens_reading_order,
    tokens_to_reading_text,
)
from ..preprocess import conservative_deskew_and_contrast, split_image_tiles
from ..schemas import DocumentRecord, OCRToken, PagePrediction
from .base import BaseOCRAdapter


def _poly_to_xyxy(poly: Any) -> List[float]:
    arr = np.asarray(poly, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [
        float(arr[:, 0].min()),
        float(arr[:, 1].min()),
        float(arr[:, 0].max()),
        float(arr[:, 1].max()),
    ]


def _deduplicate_tile_tokens(tokens: List[OCRToken], iou_thresh: float = 0.55) -> List[OCRToken]:
    """Suppress duplicate detections from overlapping high-res image tiles."""
    if len(tokens) <= 1:
        return tokens
    ordered = sorted(tokens, key=lambda t: t.confidence, reverse=True)
    kept: List[OCRToken] = []
    for cand in ordered:
        cx1, cy1, cx2, cy2 = cand.bbox_xyxy
        c_area = max(1.0, (cx2 - cx1) * (cy2 - cy1))
        duplicate = False
        for prev in kept:
            px1, py1, px2, py2 = prev.bbox_xyxy
            ix1 = max(cx1, px1)
            iy1 = max(cy1, py1)
            ix2 = min(cx2, px2)
            iy2 = min(cy2, py2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                p_area = max(1.0, (px2 - px1) * (py2 - py1))
                iou = inter / max(1.0, c_area + p_area - inter)
                if iou >= iou_thresh or inter / min(c_area, p_area) >= 0.75:
                    if cand.text.strip() == prev.text.strip() or len(cand.text.strip()) <= len(prev.text.strip()):
                        duplicate = True
                        break
        if not duplicate:
            kept.append(cand)
    return kept


def _extract_tokens_from_ocr_res(res_obj: Any, page_index: int, x_off: int = 0, y_off: int = 0) -> List[OCRToken]:
    """Normalize PaddleOCR 3.x OCRResult into OCRToken list."""
    rec_texts = list(res_obj.get("rec_texts", []) or [])
    rec_scores = list(res_obj.get("rec_scores", []) or [])
    rec_polys = list(res_obj.get("rec_polys", []) or [])
    if not rec_polys:
        rec_polys = list(res_obj.get("dt_polys", []) or [])

    tokens: List[OCRToken] = []
    for idx, txt in enumerate(rec_texts):
        text_str = str(txt)
        if not text_str.strip():
            continue
        score = float(rec_scores[idx]) if idx < len(rec_scores) else 0.0
        poly_raw = rec_polys[idx] if idx < len(rec_polys) else [[0, 0], [0, 0], [0, 0], [0, 0]]
        poly_arr = np.asarray(poly_raw, dtype=float).tolist()
        shifted_poly = [[float(pt[0]) + x_off, float(pt[1]) + y_off] for pt in poly_arr]
        xyxy = _poly_to_xyxy(shifted_poly)
        tokens.append(
            OCRToken(
                text=text_str,
                confidence=score,
                bbox_xyxy=xyxy,
                poly=shifted_poly,
                page_index=page_index,
                source="paddleocr",
            )
        )
    return tokens


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if hasattr(obj, "json"):
        return _to_json_safe(obj.json)
    return obj


class PaddleOCRAdapter(BaseOCRAdapter):
    """Local CPU adapter wrapping paddleocr.PaddleOCR."""

    def __init__(self, spec, *, offline: bool = False) -> None:
        super().__init__(spec, offline=offline)
        self._ocr: Any = None
        self._nn_timer_acc: float = 0.0

    def _install_runner_timing_hooks(self) -> None:
        """Instrument underlying PaddleX runners to measure neural-net forward time separately."""
        if self._ocr is None:
            return
        try:
            pipe = self._ocr.paddlex_pipeline
            inner = getattr(pipe, "_pipeline", pipe)
            for attr_name in ("text_det_model", "text_rec_model", "textline_orientation_model"):
                predictor = getattr(inner, attr_name, None)
                if predictor is None:
                    continue
                runner = getattr(predictor, "runner", None)
                if runner is None or getattr(runner, "_bench_wrapped", False):
                    continue
                orig_call = runner.__call__
                adapter = self

                def _make_wrapped(fn):
                    def _wrapped(*args, **kwargs):
                        t_start = time.perf_counter()
                        try:
                            return fn(*args, **kwargs)
                        finally:
                            adapter._nn_timer_acc += time.perf_counter() - t_start

                    return _wrapped

                runner.__call__ = _make_wrapped(orig_call)
                runner._bench_wrapped = True
        except Exception:
            # Instrumentation is best-effort and must never break inference
            pass

    def initialize(self) -> None:
        enforce_cpu_env(
            cpu_threads=self.spec.cpu_threads,
            enable_mkldnn=self.spec.enable_mkldnn,
            offline=self.offline,
        )
        paddle_info = assert_paddle_cpu_runtime()
        from paddleocr import PaddleOCR

        t0 = time.perf_counter()
        init_kwargs: Dict[str, Any] = {
            "use_doc_orientation_classify": self.spec.use_doc_orientation_classify,
            "use_doc_unwarping": self.spec.use_doc_unwarping,
            "use_textline_orientation": self.spec.use_textline_orientation,
            "device": "cpu",
            "enable_mkldnn": self.spec.enable_mkldnn,
            "cpu_threads": self.spec.cpu_threads,
        }
        if self.spec.text_detection_model_name:
            init_kwargs["text_detection_model_name"] = self.spec.text_detection_model_name
        if self.spec.text_recognition_model_name:
            init_kwargs["text_recognition_model_name"] = self.spec.text_recognition_model_name
        if self.spec.text_det_limit_side_len is not None:
            init_kwargs["text_det_limit_side_len"] = self.spec.text_det_limit_side_len
        if self.spec.text_det_limit_type is not None:
            init_kwargs["text_det_limit_type"] = self.spec.text_det_limit_type
        if self.spec.text_recognition_batch_size is not None:
            init_kwargs["text_recognition_batch_size"] = self.spec.text_recognition_batch_size
        if self.spec.engine:
            init_kwargs["engine"] = self.spec.engine

        self._ocr = PaddleOCR(**init_kwargs)
        self.startup_s = time.perf_counter() - t0
        self._install_runner_timing_hooks()

        merged_cfg = getattr(self._ocr, "_merged_paddlex_config", {}) or {}
        submods = merged_cfg.get("SubModules", {}) if isinstance(merged_cfg, dict) else {}
        det_name = (
            submods.get("TextDetection", {}).get("model_name")
            or self.spec.text_detection_model_name
        )
        rec_name = (
            submods.get("TextRecognition", {}).get("model_name")
            or self.spec.text_recognition_model_name
        )
        self.model_names_used = [m for m in (det_name, rec_name) if m]
        if self.spec.use_doc_orientation_classify:
            self.model_names_used.append("PP-LCNet_x1_0_doc_ori")
        if self.spec.use_doc_unwarping:
            self.model_names_used.append("UVDoc")
        if self.spec.use_textline_orientation:
            self.model_names_used.append("PP-LCNet_x1_0_textline_ori")

        self.runtime_info = {
            **paddle_info,
            "engine": self.spec.engine or "paddle_static",
            "run_mode": "mkldnn" if self.spec.enable_mkldnn else "paddle",
            "cpu_threads": self.spec.cpu_threads,
            "offline": self.offline,
            "models": self.model_names_used,
        }

    def predict_document(
        self,
        record: DocumentRecord,
        *,
        raw_output_dir: Optional[Path] = None,
        max_pages: Optional[int] = None,
    ) -> List[PagePrediction]:
        if self._ocr is None:
            raise RuntimeError("Adapter must be initialized before predict_document().")

        proc = psutil.Process()
        t_load0 = time.perf_counter()
        rgb_pages, page_metas, load_err = load_document_pages_as_rgb(
            Path(record.file_path),
            dpi=self.spec.dpi,
            max_pages=max_pages,
        )
        if load_err is not None:
            return [
                PagePrediction(
                    doc_id=record.doc_id,
                    page_index=0,
                    status="error",
                    route_used=self.spec.config_id,
                    e2e_s=time.perf_counter() - t_load0,
                    backend_info=self.runtime_info,
                    error_message=load_err,
                )
            ]

        outputs: List[PagePrediction] = []
        for idx, (rgb, meta) in enumerate(zip(rgb_pages, page_metas)):
            page_t0 = time.perf_counter()
            render_s = float(meta.get("render_s", 0.0))
            if meta.get("blank_image"):
                outputs.append(
                    PagePrediction(
                        doc_id=record.doc_id,
                        page_index=idx,
                        status="ok",
                        route_used=self.spec.config_id,
                        raw_text="",
                        tokens=[],
                        image_width=meta.get("width"),
                        image_height=meta.get("height"),
                        dpi=meta.get("dpi"),
                        render_s=render_s,
                        e2e_s=render_s + (time.perf_counter() - page_t0),
                        peak_rss_mb=round(proc.memory_info().rss / (1024.0 * 1024.0), 2),
                        backend_info={**self.runtime_info, "blank_image": True},
                    )
                )
                continue

            prep_t0 = time.perf_counter()
            work_rgb = rgb
            prep_meta: Dict[str, Any] = {}
            if self.spec.preprocess_mode == "deskew_clahe":
                work_rgb, prep_meta = conservative_deskew_and_contrast(work_rgb)
            # PaddleX ReadImage expects BGR uint8 arrays
            bgr = np.ascontiguousarray(work_rgb[:, :, ::-1])
            preprocess_s = time.perf_counter() - prep_t0

            tiles: List[Tuple[int, int, np.ndarray]]
            if self.spec.tiled:
                tiles = split_image_tiles(
                    bgr,
                    rows=self.spec.tile_rows,
                    cols=self.spec.tile_cols,
                )
            else:
                tiles = [(0, 0, bgr)]

            self._nn_timer_acc = 0.0
            proc.cpu_percent(interval=None)
            pred_t0 = time.perf_counter()
            all_tokens: List[OCRToken] = []
            raw_payloads: List[Any] = []
            try:
                for x_off, y_off, tile_bgr in tiles:
                    res_list = self._ocr.predict(tile_bgr)
                    for r in res_list:
                        all_tokens.extend(
                            _extract_tokens_from_ocr_res(r, idx, x_off=x_off, y_off=y_off)
                        )
                        raw_payloads.append(_to_json_safe(r.json if hasattr(r, "json") else dict(r)))
                pipeline_predict_s = time.perf_counter() - pred_t0
                cpu_pct = float(proc.cpu_percent(interval=None))
            except Exception as exc:
                outputs.append(
                    PagePrediction(
                        doc_id=record.doc_id,
                        page_index=idx,
                        status="error",
                        route_used=self.spec.config_id,
                        image_width=meta.get("width"),
                        image_height=meta.get("height"),
                        dpi=meta.get("dpi"),
                        render_s=render_s,
                        preprocess_s=preprocess_s,
                        e2e_s=render_s + (time.perf_counter() - page_t0),
                        peak_rss_mb=round(proc.memory_info().rss / (1024.0 * 1024.0), 2),
                        backend_info=self.runtime_info,
                        error_message=f"predict_error: {type(exc).__name__}: {exc}",
                    )
                )
                continue

            if self.spec.tiled and len(tiles) > 1:
                all_tokens = _deduplicate_tile_tokens(all_tokens)
            ordered = sort_tokens_reading_order(all_tokens)
            raw_text = tokens_to_reading_text(ordered)
            rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
            e2e_s = render_s + (time.perf_counter() - page_t0)

            raw_path_str: Optional[str] = None
            if raw_output_dir is not None:
                raw_output_dir.mkdir(parents=True, exist_ok=True)
                out_file = raw_output_dir / f"{record.doc_id}_p{idx}.json"
                out_file.write_text(
                    json.dumps(
                        {
                            "doc_id": record.doc_id,
                            "page_index": idx,
                            "config_id": self.spec.config_id,
                            "models": self.model_names_used,
                            "raw_results": raw_payloads,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                raw_path_str = str(out_file)

            nn_s = self._nn_timer_acc if self._nn_timer_acc > 0 else pipeline_predict_s
            outputs.append(
                PagePrediction(
                    doc_id=record.doc_id,
                    page_index=idx,
                    status="ok",
                    route_used=self.spec.config_id,
                    raw_text=raw_text,
                    tokens=ordered,
                    image_width=meta.get("width"),
                    image_height=meta.get("height"),
                    dpi=meta.get("dpi"),
                    render_s=round(render_s, 6),
                    preprocess_s=round(preprocess_s, 6),
                    model_predict_s=round(nn_s, 6),
                    e2e_s=round(e2e_s, 6),
                    peak_rss_mb=round(rss_mb, 2),
                    cpu_percent=round(cpu_pct, 2),
                    backend_info={
                        **self.runtime_info,
                        "pipeline_predict_s": round(pipeline_predict_s, 6),
                        "nn_infer_s": round(self._nn_timer_acc, 6),
                        "preprocess": prep_meta,
                        "tiled": self.spec.tiled,
                    },
                    raw_output_path=raw_path_str,
                )
            )
        return outputs

    def close(self) -> None:
        if self._ocr is not None:
            try:
                self._ocr.close()
            except Exception:
                pass
            self._ocr = None
