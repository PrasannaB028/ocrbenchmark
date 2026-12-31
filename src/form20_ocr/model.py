"""Form 20 model: PDF or image in, every form item + RC-style details out. CPU only, nothing leaves the machine."""

from __future__ import annotations

import io
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageOps, ImageSequence

from invoice_ocr.pdf_native import extract_native_pdf_pages
from invoice_ocr.schemas import OCRToken, PagePrediction

from .correct import correct, find_bank, snap
from .documents import NAMES, classify, extract_document
from .confidence import summarize
from .engine import MODELS_DIR, Box, CascadeReader, TextReader
from .form import FORM_ITEMS, Value, extract_form20, is_form20, match_labels
from .layout import PAGE1, PAGE2, ROWS, Line, assign_rows, find_columns, flatten, merge_lines
from .validate import validate

try:  # iPhone photos; optional package
    from pillow_heif import register_heif_opener

    register_heif_opener()
    _HEIC = {".heic", ".heif"}
except ImportError:
    _HEIC = set()

MODEL_ID = "form20_v2"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".jfif", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
SUPPORTED_EXTS = IMAGE_EXTS | {".pdf"} | _HEIC
PAGE_SIDE = 1800  # long side in pixels: enough for the small print, cheap to process
MAX_PAGES = 12
_ITEMS = [[i for i in FORM_ITEMS if i.key in ROWS and ROWS[i.key][0] == n] for n in (0, 1)]


_PAGE3_RE = re.compile(r"pothecat|irepurch|purchaseag|financier|ofinspection|hicleabove|abovedesc")
_HYP_RE = re.compile(r"hyp\w{3,9}ndetail|cat[il]\w{1,3}ty|ancier\w{0,2}s?\wame|onde?tails?1?hyp")
# Printed on every Form 20 seen so far: if a scan has no value here, it was hidden or unreadable, not blank.
ALWAYS_FILLED = (
    "owner_name", "relation", "permanent_address", "temporary_address", "ownership_type", "dealer", "vehicle_class",
    "vehicle_condition", "body_type", "vehicle_type", "maker_name", "manufacture_month", "cylinders", "horse_power",
    "cubic_capacity", "model_name", "chassis_number", "engine_number", "seating_capacity", "fuel", "unladen_weight",
    "colour", "ac_fitted", "gross_vehicle_weight", "mobile", "registering_authority",
)


@dataclass
class ScanPage:
    kind: str = "other"  # page1 | page2 | page3 | other
    pred: Optional[PagePrediction] = None
    rows: Dict[str, Value] = field(default_factory=dict)


def _fit(bgr: np.ndarray) -> np.ndarray:
    s = PAGE_SIDE / max(bgr.shape[:2])
    if 0.8 < s < 1.05:
        return bgr
    return cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def _tokens(lines: Sequence[Line], page: int) -> List[OCRToken]:
    out = []
    for l in lines:
        if l.text:
            box = [l.x, l.y - l.h / 2, l.x + l.box.x2 - l.box.x1, l.y + l.h / 2]
            out.append(OCRToken(text=l.text, confidence=l.box.conf, bbox_xyxy=box, poly=[], page_index=page))
    return out


def _page(lines: Sequence[Line], index: int, shape: Tuple[int, ...]) -> PagePrediction:
    groups = merge_lines([l for l in lines if l.text])
    raw = "\n".join(" ".join(l.text for l in g) for g in groups)
    return PagePrediction(doc_id="form20", page_index=index, status="ok", route_used="scan", raw_text=raw,
                          tokens=_tokens(lines, index), image_width=shape[1], image_height=shape[0])


def _axle_values(labels: Sequence[Line], values: Sequence[Line], h: float) -> Dict[str, Line]:
    """Items 30-33 and 36-37 repeat "a) Front axle ... d) Tandem axle": the heading above tells which list it is."""
    out: Dict[str, Line] = {}
    block, trailer = "tyres", ""
    for l in sorted(labels, key=lambda l: l.y):
        t = re.sub(r"[^a-z]", "", l.text.lower())
        if re.search(r"semitrail|eachaxle", t):
            trailer = "trailer_"
        if re.search(r"tyre|plyrat|descriptionsi", t):
            block = "tyres"
        elif re.search(r"maxim|axl?\w{0,2}w\w{1,3}ght|kg", t):
            block = "max_axle_weight"
        elif re.search(r"gr\w{2,4}veh", t):
            block = "gross_weight"
        key = None
        part = next((k for k, rx in (("front", "fr[o0]?nt"), ("rear", "rear"), ("other", "[o0]\\w?her"), ("tandem", "tand|ndem")) if re.search(rx, t)), None)
        size = re.search(r"length|width|height|hang", t)
        if part and block in ("tyres", "max_axle_weight"):
            key = f"{trailer}{block}_{part}"
        elif size:
            key = "overhang" if size.group() == "hang" else f"overall_{size.group()}"
        elif block == "gross_weight" and re.search(r"certif|toberegis", t):
            key = "gross_weight_certified" if "certif" in t else "gross_weight_registered"
        shape = r"\d{2,3}\D.*" if key and "tyres" in key else r"\d[\d.]*"  # a weight is never put in a tyre field
        near = [v for v in values if abs(v.y - l.y) < 0.5 * h and v.x > l.x + 3 * h and re.fullmatch(shape, v.text.strip(" :.;,|-*'"))]
        if key and near:
            out[key] = min(near, key=lambda v: abs(v.y - l.y))
    return out


class Form20Model:
    """``threads`` = CPU threads used for one document. Safe to call from several threads."""

    def __init__(self, threads: int = 4, models_dir: Optional[Path] = None) -> None:
        kw = {"models_dir": models_dir} if models_dir else {}
        self.fast = TextReader(1, rec="PP-OCRv6_tiny_rec", **kw)
        strong = (Path(models_dir or MODELS_DIR) / "PP-OCRv6_medium_rec" / "inference.onnx").is_file()
        self.sharp = CascadeReader(TextReader(1, rec="PP-OCRv6_small_rec", share=self.fast, **kw),
                                   TextReader(1, rec="PP-OCRv6_medium_rec", share=self.fast, **kw) if strong else None)
        self._work = ThreadPoolExecutor(threads, thread_name_prefix="form20_read")
        self._pages = ThreadPoolExecutor(threads, thread_name_prefix="form20_page")
        self._slots = threading.BoundedSemaphore(threads)

    def close(self) -> None:
        self._pages.shutdown(wait=True)
        self._work.shutdown(wait=True)

    # -- input --------------------------------------------------------------------------------
    @staticmethod
    def _images(data: bytes) -> List[np.ndarray]:
        out = []
        with Image.open(io.BytesIO(data)) as im:
            for frame in ImageSequence.Iterator(im):
                rgb = ImageOps.exif_transpose(frame).convert("RGB")
                out.append(np.asarray(rgb)[:, :, ::-1])
                if len(out) >= MAX_PAGES:
                    break
        return out

    @staticmethod
    def _render(path: Path, index: int) -> np.ndarray:
        with pymupdf.open(str(path)) as doc:  # one handle per call: PyMuPDF documents are not thread-safe
            page = doc[index]
            zoom = PAGE_SIDE / max(page.rect.width, page.rect.height)
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False, colorspace=pymupdf.csRGB)
            return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3)[:, :, ::-1].copy()

    # -- one scanned page -----------------------------------------------------------------------
    def read_scan(self, bgr: np.ndarray, index: int) -> ScanPage:
        turn = self.fast.turns(bgr)
        page = self._read_turned(bgr, index, turn)
        if page.kind == "other" and page.pred and page.pred.tokens:
            # Photos or stamps on a page can fool the orientation check; upside-down text reads as low-confidence junk.
            if np.median([t.confidence for t in page.pred.tokens]) < 0.8:
                second = self._read_turned(bgr, index, (turn + 2) % 4)
                return second if second.kind != "other" else page
        return page

    def _read_turned(self, bgr: np.ndarray, index: int, turn: int) -> ScanPage:
        with self._slots:
            full = np.ascontiguousarray(bgr)
            if turn:
                full = np.ascontiguousarray(np.rot90(full, -turn % 4))
            bgr = _fit(full)
            boxes = self.fast.detect(bgr)
        lines = sorted(flatten(boxes), key=lambda l: l.y)
        if len(lines) < 5:
            return ScanPage(pred=_page([], index, bgr.shape))
        h, (label, value) = lines[0].h, find_columns(lines, bgr.shape[1])
        read = lambda ls, reader: reader.read(bgr, [l.box for l in ls if not l.text], pool=self._work)
        if label is None:
            label = (float(np.median([l.x for l in lines])), 0.0)
        dist = lambda l: l.x - label[0] - label[1] * l.y
        left = [l for l in lines if dist(l) < 8 * h and l.box.width > 2 * h]

        # Look at a few lines first: receipts, ID cards and blank backs are dropped without reading them.
        read(left[:14], self.fast)
        probe = _page(left[:14], index, bgr.shape)
        text = re.sub(r"[^a-z0-9]", "", probe.raw_text.lower())
        probe.image_width = 10**9  # everything passed in is already known to be in the label column
        third = bool(_PAGE3_RE.search(text))
        weak = not third and value is not None and len(match_labels([probe])) < 3
        if weak:  # two columns like a form, but the labels are too blurred for the fast reader
            again = [l for l in left if l.box.width > 4 * h][:12]
            self.sharp.read(bgr, [l.box for l in again], pool=self._work)
            probe = _page(again, index, bgr.shape)
            probe.image_width = 10**9
        if not third and len(match_labels([probe])) < 3:
            read(lines[:16], self.fast)
            wider = _page(lines[:16], index, bgr.shape)
            third = bool(_PAGE3_RE.search(re.sub(r"[^a-z0-9]", "", wider.raw_text.lower())))
            if not third:
                return ScanPage(pred=wider)
        if third and len(match_labels([probe])) < 4:
            head = [l for l in lines if l.y < lines[0].y + 3 * h]
            self.sharp.read(bgr, [l.box for l in head], pool=self._work)
            return ScanPage("page3", _page(head, index, bgr.shape), self._read_hypothecation(full, lines, h, full.shape[0] / bgr.shape[0], index))

        # Every item label has its number printed beside it; wrapped label lines need not be read.
        marks = [l.y for l in lines if -5 * h < dist(l) < -0.8 * h]
        numbered = [l for l in left if dist(l) < -0.8 * h or any(abs(l.y - y) < 0.6 * h for y in marks)]
        read(numbered if len(numbered) >= 10 else left, self.fast)
        labels_page = _page(left, index, bgr.shape)
        labels_page.image_width = 10**9
        found = [match_labels([labels_page], items) for items in _ITEMS]
        if max(map(len, found)) < 9:
            self.sharp.read(bgr, [l.box for l in (numbered if len(numbered) >= 10 else left)], pool=self._work)
            labels_page = _page(left, index, bgr.shape)
            labels_page.image_width = 10**9
            found = [match_labels([labels_page], items) for items in _ITEMS]
        n = int(len(found[1]) > len(found[0]))
        rows = (PAGE1, PAGE2)[n]
        ys: Dict[str, float] = {}
        for item, _, tok in found[n]:
            ys[item.key] = (tok.bbox_xyxy[1] + tok.bbox_xyxy[3]) / 2
        if not ys:
            return ScanPage(pred=labels_page)
        first = min(ys.values())
        if rows[0].key not in ys:
            first -= min(ROWS[k][1].top for k in ys) * h
        if value is None:
            value = (label[0] + (25 if n == 0 else 20.6) * h, label[1])
        off = lambda l: l.x - value[0] - value[1] * l.y
        head = [l for l in lines if l.y < first - 0.8 * h]
        body = [l for l in lines if l.y >= first - 1.8 * h]  # overlap: a curled corner lifts the first value
        col = [l for l in body if -2.2 * h < off(l) < 1.8 * h and l.box.width > 0.35 * h
               and not (off(l) < -0.8 * h and l.box.width < 1.1 * h)]  # the latter are printed colons
        for l in body:  # rest of a value line that was detected in pieces
            if off(l) >= 1.8 * h and any(abs(l.y - c.y) < 0.4 * h and -0.5 * h < l.box.x1 - c.box.x2 < 2 * h for c in col):
                col.append(l)
        central: List[Line] = []
        if n == 1:  # tyre / axle / size rows have their own, more central value position
            central = [l for l in body if l not in col and l.box.width > 0.85 * h and 8.5 * h < dist(l) and off(l) <= -2.2 * h
                    and ys.get("manufactured_location", first + 7 * h) + 3 * h < l.y]
        self.sharp.read(bgr, [l.box for l in {id(l): l for l in head + col + central}.values()], pool=self._work)
        central = [l for l in central if re.search(r"\d", l.text)]
        col = [l for l in col if re.search(r"[A-Za-z0-9]", l.text)]
        placed = assign_rows(rows, ys, merge_lines(col), h)
        out: Dict[str, Value] = {}
        for key, groups in placed.items():
            joined = ""
            for g in groups:
                part = " ".join(l.text for l in g).strip()
                joined += part if not joined or joined.endswith("-") else " " + part
            conf = min(l.box.conf for g in groups for l in g)
            fixed = correct(key, joined)
            if fixed:
                out[key] = (fixed, conf, index)
        if central:  # goods vehicles only
            sub_rows = [l for l in left if min(c.y for c in central) - 14 * h < l.y < max(c.y for c in central) + h]
            read([l for l in sub_rows if not l.text], self.fast)
            axles = _axle_values(sub_rows, central, h)
            if len(axles) < len(central):
                out["_axles_unread"] = ("yes", None, index)
            for key, l in axles.items():
                fixed = correct(key, l.text)
                if fixed:
                    out[key] = (fixed, l.box.conf, index)
        return ScanPage(f"page{n + 1}", _page(lines, index, bgr.shape), out)

    def _read_hypothecation(self, full: np.ndarray, seen: Sequence[Line], h: float, zoom: float, index: int) -> Dict[str, Value]:
        """The financier is in the smallest print of the form: read just that strip in full resolution."""
        norm = [(l, re.sub(r"[^a-z]", "", l.text.lower())) for l in seen if l.text]
        exact = [l.box for l, t in norm if re.search(r"hypothecationde|cationtype", t)]
        near = [l.box for l, t in norm if re.search(r"hirepurch|favou|abovedesc|notheld", t) and "signature" not in t]
        if exact:
            y1, y2 = min(b.quad[:, 1].min() for b in exact) - 2.5 * h, max(b.quad[:, 1].max() for b in exact) + 2.5 * h
        elif near:
            y1 = min(b.cy for b in near) - 2 * h
            y2 = y1 + 11 * h
        else:
            y1, y2 = 0.0, 0.3 * full.shape[0] / zoom
        s = min(1.6, 1900 / full.shape[1])
        top = full[max(0, int(y1 * zoom)) : int(y2 * zoom)]
        if min(top.shape[:2]) < 10:
            return {}
        top = cv2.resize(top, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        with self._slots:
            boxes = self.fast.detect(top, side=1900)
        lines = sorted(flatten(boxes), key=lambda l: l.y)
        if not lines:
            return {}
        self.fast.read(top, [l.box for l in lines if l.box.width > 3 * l.h], pool=self._work)
        groups = merge_lines(lines)
        hits = [g for g in groups if _HYP_RE.search(re.sub(r"[^a-z]", "", " ".join(l.text for l in g).lower()))]
        again = hits or [g for g in groups if sum(l.box.width for l in g) > 8 * g[0].h]
        self.sharp.read(top, [l.box for g in again for l in g], pool=self._work)
        if not hits:
            hits = [g for g in again if _HYP_RE.search(re.sub(r"[^a-z]", "", " ".join(l.text for l in g).lower()))]
        text = " ".join(l.text for g in hits for l in g)
        conf = min((l.box.conf for g in hits for l in g), default=0.0)
        out: Dict[str, Value] = {}
        seen_conf = [l.box.conf for g in again for l in g if l.text]
        if not hits and (not seen_conf or np.median(seen_conf) < 0.88):
            out["_financier_unread"] = ("yes", conf, index)  # too blurred to say that there is no loan
        kind = re.search(r"Type\s*[:：.]?\s*(HT|HP|LA|HR)\b", text, re.I)
        if kind:
            out["hypothecation_type"] = (kind.group(1).upper(), conf, index)
        m = re.search(r"n?anc[il]er.{0,3}s?\s*.?ame\s*[:：.]?\s*(.{3,}?)(?:\s+S[a-z]{2,6}\s*o[a-z]{1,3}\b.*)?$", text, re.I)
        name = correct("financier", m.group(1)) if m else None
        bank = find_bank(name or text)
        if bank:
            out["financier"] = (bank, conf if name else min(conf, 0.75), index)
        elif name and conf > 0.85 and re.search(r"[A-Z]{3}", name):
            out["financier"] = (name, conf, index)
        else:  # line hidden under a stamp: the lender's own stamp still names it, but have it checked
            banks = [find_bank(" ".join(l.text for l in g)) for g in again if g not in hits]
            if any(banks):
                out["financier"] = (next(b for b in banks if b), 0.6, index)
            elif kind or name or re.search(r"\(\s*1\s*\)|cat\w{2,4}\s*Ty", text):
                out["_financier_unread"] = ("yes", conf, index)
        return out

    # -- document -------------------------------------------------------------------------------
    def extract(self, source: Union[str, Path, Sequence[Union[str, Path]]], expect: Optional[str] = None) -> Dict[str, Any]:
        """``source``: one file, or several photos / files that are the pages of one document.
        ``expect``: "form20", "rc" or "hsrp" to accept only that document; None accepts all three."""
        return summarize(self._checked(source, expect))

    def _checked(self, source: Union[str, Path, Sequence[Union[str, Path]]], expect: Optional[str]) -> Dict[str, Any]:
        out = self._extract(source)
        if not out["ok"]:
            return out
        if expect and out["document_type"] != expect:
            wrong = NAMES[out["document_type"]]
            return {k: out[k] for k in ("model", "file_name", "page_count", "time_s")} | {
                "ok": False, "document_type": out["document_type"], "quality": "error", "flags": [], "error_code": "wrong_document",
                "error": f"Wrong document: this is {wrong}, but {NAMES[expect]} is needed"}
        out["validation"] = validate(out)
        if out["document_type"] != "form20":
            details = out.get("rc_details") or out["hsrp_details"]
            out["flags"] += [f"low_confidence_{k}" for k, f in details.items() if f["value"] and f["confidence"] < 0.8]
        if not out["validation"]["valid"] or out["flags"]:
            out["quality"] = "partial" if out["quality"] == "complete" else out["quality"]
        return out

    def _boxes(self, native: Sequence[PagePrediction], jobs: Sequence[Tuple[int, Any]]) -> Tuple[List[Box], List[Tuple[np.ndarray, List[Tuple[Box, Box]]]]]:
        """All text lines of the first pages, one below the other, for papers that are not a Form 20."""
        boxes: List[Box] = []
        images: List[Tuple[np.ndarray, List[Tuple[Box, Box]]]] = []  # page, (box in the stack of pages, box on its page)
        top = 0.0
        for p in native[:3]:
            for t in p.tokens:
                x1, y1, x2, y2 = t.bbox_xyxy
                quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32) + np.array([0, top], np.float32)
                boxes.append(Box(quad, t.text, t.confidence))
            top += 1.2 * max((t.bbox_xyxy[3] for t in p.tokens), default=0.0)
        for _, load in jobs[: 3 - len(native[:3])]:
            bgr = np.ascontiguousarray(load())
            if max(bgr.shape[:2]) > PAGE_SIDE:
                bgr = _fit(bgr)
            found = self.fast.detect(bgr)
            if len(found) >= 8 and self.fast.turns(bgr):
                bgr = np.ascontiguousarray(np.rot90(bgr, -self.fast.turns(bgr) % 4))
                found = self.fast.detect(bgr)
            self.sharp.first.read(bgr, found, pool=self._work)  # enough to tell what it is
            images.append((bgr, [(b, replace(b)) for b in found]))
            for b in found:
                b.quad = b.quad + np.array([0, top], b.quad.dtype)
            boxes += [b for b in found if b.text]
            top += 1.2 * bgr.shape[0]
        return boxes, images

    def _other_document(self, out: Dict[str, Any], native: Sequence[PagePrediction], jobs: Sequence[Tuple[int, Any]]) -> None:
        boxes, images = self._boxes(native, jobs)
        text = re.sub(r"[^a-z0-9]", "", " ".join(b.text for b in boxes).lower())
        kind = classify(boxes, photo=not native)
        if kind != "other":
            for bgr, pairs in images:  # accepted: now read it as carefully as a Form 20
                self.sharp.read(bgr, [own for _, own in pairs], pool=self._work)
                for b, own in pairs:
                    b.text, b.conf, b.low = own.text, own.conf, own.low
            out.update(ok=True, document_type=kind, quality="complete", form_pages=[], **extract_document(kind, boxes))
            return
        code, error = "unsupported_document", "Wrong document: only Form 20, RC and HSRP are accepted"
        if re.search(r"irepurchase", text) and re.search(r"officeendorsement|specimensignature", text):
            out["document_type"] = "form20"
            code, error = "incomplete_form20", "Only page 3 of a Form 20 was found. Send all pages of the form together"
        elif "form20" in text and re.search(r"registeringauthority|registrationofamotorvehicle", text):
            code, error = "empty_form20", "This Form 20 is blank or its details cannot be read"
        elif re.search(r"taxinvoice|gstin", text):
            error += ". This looks like an invoice"
        elif len(text) < 15:
            error += ". No readable document text was found in this picture"
        out.update(quality="error", flags=[], error_code=code, error=error)

    def _extract(self, source: Union[str, Path, Sequence[Union[str, Path]]]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        paths = [Path(source)] if isinstance(source, (str, Path)) else [Path(p) for p in source]
        path = paths[0]
        for p in paths:
            if p.suffix.lower() not in SUPPORTED_EXTS:
                return self._failed(p, f"unsupported file type: {p.suffix or 'none'}", t0, "unsupported_file_type")
        native: List[PagePrediction] = []
        jobs: List[Tuple[int, Any]] = []
        try:
            for f in paths:
                first = len(native) + len(jobs)
                if f.suffix.lower() == ".pdf":
                    for p in extract_native_pdf_pages(f, doc_id="form20", dpi=150, max_pages=MAX_PAGES):
                        if p.status == "error":
                            return self._failed(f, p.error_message or "cannot open PDF", t0)
                        if p.status == "ok":
                            p.page_index += first
                            native.append(p)
                        else:
                            jobs.append((first + p.page_index, partial(self._render, f, p.page_index)))
                else:
                    jobs += [(first + i, partial(np.asarray, im)) for i, im in enumerate(self._images(f.read_bytes()))]
            scans = list(self._pages.map(lambda job: self.read_scan(job[1](), job[0]), jobs))
        except Exception as exc:  # a broken file must not stop a batch
            return self._failed(path, f"{type(exc).__name__}: {exc}", t0)

        digital, pages_native = bool(native) and is_form20(native), native
        if not digital:
            native = []
        used = [s for s in scans if s.kind != "other"]
        rows: Dict[str, Value] = {}
        for s in used:
            for key, v in s.rows.items():
                if key not in rows or (v[1] or 0) > (rows[key][1] or 0):
                    rows[key] = v
        ok = digital or len(rows) >= 8 or any(rows.get(k, ("",))[0] for k in ("chassis_number", "engine_number", "fuel"))
        out: Dict[str, Any] = {
            "ok": ok, "document_type": "form20" if ok else "other", "model": MODEL_ID, "file_name": path.name,
            "route": "digital" if digital and not used else "scan", "page_count": len(jobs) + len(native),
            "form_pages": sorted({s.kind for s in used} | ({"digital"} if digital else set())),
        }
        if ok:
            pages = sorted(native + [s.pred for s in used if s.pred], key=lambda p: p.page_index)
            out["notes"] = [] if digital or "page3" in out["form_pages"] else ["page 3 not found, so the financier is unknown"]
            unread, axles_unread = rows.pop("_financier_unread", None), rows.pop("_axles_unread", None)
            form = extract_form20(pages, rows)
            if unread and not form["form20_fields"]["financier"]["value"]:
                form["flags"].append("not_read_financier")
            if axles_unread:
                form["flags"].append("check_tyres_and_axle_weights")
            if used and not form["form20_fields"]["hypothecation_type"]["value"] and (unread or form["form20_fields"]["financier"]["value"]):
                form["flags"].append("not_read_hypothecation_type")
            for key in ("insurance_company", "financier", "registering_authority"):
                for group in ("rc_details", "form20_fields"):
                    f = form[group].get(key)
                    if f and f["value"] and used:
                        f["value"] = snap(key, f["value"])
            missing = sorted({"page1", "page2"} - {s.kind for s in used}) if not digital else []
            if missing:
                form["flags"] += [f"{m}_not_found" for m in missing]
                form["quality"] = "review_needed"
            if not digital:
                fields = form["form20_fields"]
                if fields["insurance"]["value"] and not (fields["insurance_valid_from"]["value"] and form["rc_details"]["insurance_valid_upto"]["value"]):
                    form["flags"].append("check_insurance_dates")
                if fields["seating_capacity"]["value"] in {"0", "1"}:
                    form["flags"].append("check_seating_capacity")
                unread_keys = [k for k in ALWAYS_FILLED if not form["form20_fields"][k]["value"]]
                form["flags"] += [f"not_read_{k}" for k in unread_keys]
                for n in (0, 1):
                    if f"page{n + 1}" not in missing and sum(ROWS[k][0] == n for k in unread_keys if k in ROWS) >= 3:
                        form["flags"].append(f"page{n + 1}_hard_to_read")
                        form["quality"] = "review_needed"
                        out["notes"].append(f"page {n + 1} is hard to read: use a clearer photo")
                form["flags"] += [f"check_{k}" for k, f in form["form20_fields"].items()
                                  if f["value"] and (f["confidence"] or 1) < 0.9 and f"low_confidence_{k}" not in form["flags"]]
                if form["flags"] and form["quality"] == "complete":
                    form["quality"] = "partial"
            out.update(form)
        else:
            if any(s.kind != "page3" for s in used):
                out.update(document_type="form20", quality="error", flags=[], error_code="empty_form20",
                           error="This Form 20 is blank or its details cannot be read")
                out["time_s"] = round(time.perf_counter() - t0, 3)
                return out
            try:
                self._other_document(out, pages_native, jobs)
            except Exception as exc:
                return self._failed(path, f"{type(exc).__name__}: {exc}", t0)
        out["time_s"] = round(time.perf_counter() - t0, 3)
        return out

    @staticmethod
    def _failed(path: Path, message: str, t0: float, code: str = "unreadable_file") -> Dict[str, Any]:
        return {"ok": False, "document_type": "unknown", "model": MODEL_ID, "file_name": path.name, "quality": "error",
                "flags": [], "error_code": code, "error": message, "time_s": round(time.perf_counter() - t0, 3)}
