"""Small CPU text reader for Form 20 pages: PP-OCRv6 networks on ONNX Runtime (no Paddle needed at run time)."""

from __future__ import annotations

import math
import re
from concurrent.futures import Executor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import yaml

MODELS_DIR = Path(__file__).resolve().parents[2] / "models" / "form20"
DOUBT, SURE = 0.8, 0.6  # least certain character: read again below DOUBT, ask for a check below SURE
_MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
_STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


@dataclass(eq=False)
class Box:
    """One detected text line. ``quad`` is top-left, top-right, bottom-right, bottom-left."""

    quad: np.ndarray
    text: str = ""
    conf: float = 0.0
    low: float = 0.0  # confidence of the least certain character
    curve: Optional[np.ndarray] = None  # for bent lines: cubic y(x) of the text centre, plus half height

    @property
    def x1(self) -> float:
        return float(self.quad[:, 0].min())

    @property
    def x2(self) -> float:
        return float(self.quad[:, 0].max())

    @property
    def cx(self) -> float:
        return float(self.quad[:, 0].mean())

    @property
    def cy(self) -> float:
        return float(self.quad[:, 1].mean())

    @property
    def width(self) -> float:
        return float(np.linalg.norm(self.quad[1] - self.quad[0]))

    @property
    def height(self) -> float:
        return float(np.linalg.norm(self.quad[3] - self.quad[0]))

    @property
    def slope(self) -> float:
        d = self.quad[1] - self.quad[0] + self.quad[2] - self.quad[3]
        return float(d[1] / d[0]) if d[0] else 0.0


def _session(path: Path, threads: int) -> ort.InferenceSession:
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.inter_op_num_threads = 1
    opt.log_severity_level = 3
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), opt, providers=["CPUExecutionProvider"])


def keep_spaces(text: str, other: str) -> str:
    """``text`` plus the spaces between letters that only ``other``, a reading of the same line, has."""
    if len(text.replace(" ", "")) != len(other.replace(" ", "")):
        return text
    gaps, n = set(), 0
    for i, ch in enumerate(other):
        if ch != " ":
            n += 1
        elif 0 < i < len(other) - 1 and other[i - 1].isalpha() and other[i + 1].isalpha():
            gaps.add(n)
    out, n = "", 0
    for ch in text:
        if ch != " ":
            if n in gaps and out[-1:].isalpha() and ch.isalpha():
                out += " "
            n += 1
        out += ch
    return out


class CascadeReader:
    """A quick reader for every line; a stronger, slower one only for lines with a doubtful character."""

    def __init__(self, first: "TextReader", second: Optional["TextReader"], doubt: float = DOUBT) -> None:
        self.first, self.second, self.doubt = first, second, doubt

    def read(self, bgr: np.ndarray, boxes: Sequence[Box], pool: Optional[Executor] = None) -> None:
        self.first.read(bgr, boxes, pool=pool)
        if self.second is None:
            return
        again = [b for b in boxes if b.text and b.low < self.doubt and (b.width > 1.2 * b.height or b.conf > 0.5)]
        before = [(b.text, b.conf, b.low) for b in again]
        self.second.read(bgr, again, pool=pool)
        for b, old in zip(again, before):
            if b.conf < old[1] - 0.05:
                b.text, b.conf, b.low = old
            elif b.low < SURE and re.sub(r"\W", "", b.text) != re.sub(r"\W", "", old[0]):
                b.conf = min(b.conf, 0.85)  # two readers disagree and neither is sure: have it checked
            b.text = keep_spaces(b.text, old[0])


class TextReader:
    def __init__(self, threads: int = 1, models_dir: Path = MODELS_DIR, rec: str = "PP-OCRv6_tiny_rec",
                 share: Optional["TextReader"] = None) -> None:
        self.det = share.det if share else _session(models_dir / "PP-OCRv6_tiny_det" / "inference.onnx", threads)
        self.ori = share.ori if share else _session(models_dir / "PP-LCNet_x1_0_doc_ori" / "inference.onnx", threads)
        self.rec = _session(models_dir / rec / "inference.onnx", threads)
        cfg = yaml.safe_load((models_dir / rec / "inference.yml").read_text(encoding="utf-8"))
        self.chars = [""] + [str(c) for c in cfg["PostProcess"]["character_dict"]] + [" "]

    # -- page orientation ---------------------------------------------------------------------
    def turns(self, bgr: np.ndarray) -> int:
        """Quarter turns needed to bring the page upright (for ``np.rot90``)."""
        h, w = bgr.shape[:2]
        s = 256 / min(h, w)
        im = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        y, x = (im.shape[0] - 224) // 2, (im.shape[1] - 224) // 2
        inp = (im[y : y + 224, x : x + 224, ::-1].astype(np.float32) - _MEAN) / _STD
        out = self.ori.run(None, {self.ori.get_inputs()[0].name: inp.transpose(2, 0, 1)[None]})[0][0]
        turn = int(out.argmax())
        return turn if out[turn] > 0.6 else 0

    # -- detection ----------------------------------------------------------------------------
    def detect(self, bgr: np.ndarray, side: int = 960) -> List[Box]:
        h, w = bgr.shape[:2]
        s = min(1.0, side / max(h, w))
        nh, nw = max(32, round(h * s / 32) * 32), max(32, round(w * s / 32) * 32)
        inp = (cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) - _MEAN) / _STD
        prob = self.det.run(None, {self.det.get_inputs()[0].name: inp.transpose(2, 0, 1)[None]})[0][0, 0]
        contours, _ = cv2.findContours((prob > 0.2).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        scale = np.array([w / nw, h / nh], np.float32)
        boxes: List[Box] = []
        for c in contours:
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
            if min(rw, rh) < 2:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            mask = np.zeros((bh, bw), np.uint8)
            cv2.fillPoly(mask, [c - [x, y]], 1)
            if cv2.mean(prob[y : y + bh, x : x + bw], mask)[0] < 0.4:
                continue
            grow = 2 * 1.4 * rw * rh / (2 * (rw + rh))
            pts = cv2.boxPoints(((cx, cy), (rw + grow, rh + grow), ang)) * scale
            order = pts[np.argsort(pts[:, 0])]
            left, right = order[:2][np.argsort(order[:2, 1])], order[2:][np.argsort(order[2:, 1])]
            box = Box(np.array([left[0], right[0], right[1], left[1]], np.float32))
            if bw > 8 * min(rw, rh):
                box.curve = self._bend(mask, x, y, grow / 2, scale)
            boxes.append(box)
        return boxes

    @staticmethod
    def _bend(mask: np.ndarray, x: int, y: int, grow: float, scale: np.ndarray) -> Optional[np.ndarray]:
        """Centre line of a long text line on a curled page, or None when it is straight enough."""
        count = mask.sum(0).astype(np.float32)
        cols = np.flatnonzero(count >= 0.5 * np.median(count))
        mid = (mask[:, cols] * np.arange(mask.shape[0])[:, None]).sum(0) / count[cols]
        u = cols / max(1, mask.shape[1] - 1)
        fit = np.polyfit(u, mid, 3)
        half = float(np.median(count)) / 2 + grow
        grid = np.linspace(0, 1, 21)
        line = np.polyval(fit, grid)
        if np.abs(line - np.linspace(line[0], line[-1], 21)).max() < 0.18 * half:
            return None
        fit[-1] += y
        return np.array([*(fit * scale[1]), half * scale[1]], np.float32)

    # -- recognition --------------------------------------------------------------------------
    @staticmethod
    def _crop(bgr: np.ndarray, box: Box) -> np.ndarray:
        if box.curve is not None:
            half = float(box.curve[4])
            x1, x2 = box.x1, box.x2
            nw = max(8, math.ceil(48 * (x2 - x1) / (2 * half)))
            u = np.linspace(0, 1, nw, dtype=np.float32)
            mid = np.polyval(box.curve[:4], u).astype(np.float32)
            my = mid[None] + np.linspace(-half, half, 48, dtype=np.float32)[:, None]
            mx = np.broadcast_to(x1 + u * (x2 - x1), my.shape).astype(np.float32)
            return cv2.remap(bgr, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        w, h = max(4, box.width), max(4, box.height)
        nw = max(8, math.ceil(48 * w / h))
        dst = np.array([[0, 0], [nw, 0], [nw, 48], [0, 48]], np.float32)
        return cv2.warpPerspective(bgr, cv2.getPerspectiveTransform(box.quad, dst), (nw, 48),
                                   flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def read(self, bgr: np.ndarray, boxes: Sequence[Box], batch: int = 4, pool: Optional[Executor] = None) -> None:
        """Fill ``text`` / ``conf`` of the boxes. Similar widths go together so little padding is computed."""
        crops = sorted(((self._crop(bgr, b), b) for b in boxes), key=lambda cb: cb[0].shape[1])
        parts, i = [], 0
        while i < len(crops):
            part = [cb for cb in crops[i : i + batch] if cb[0].shape[1] <= 1.25 * crops[i][0].shape[1] + 16]
            parts.append(part)
            i += len(part)
        parts.reverse()  # longest first keeps all threads busy until the end
        list((pool.map if pool else map)(self._read_batch, parts))

    def _read_batch(self, part: Sequence[Tuple[np.ndarray, Box]]) -> None:
        width = max(32, math.ceil(max(im.shape[1] for im, _ in part) / 8) * 8)
        inp = np.zeros((len(part), 3, 48, width), np.float32)
        for k, (im, _) in enumerate(part):
            inp[k, :, :, : im.shape[1]] = (im.astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)
        out = self.rec.run(None, {self.rec.get_inputs()[0].name: inp})[0]
        for (_, box), probs in zip(part, out):
            box.text, box.conf, box.low = self._decode(probs)

    def _decode(self, probs: np.ndarray) -> Tuple[str, float, float]:
        ids = probs.argmax(1)
        keep = (ids != 0) & np.concatenate(([True], ids[1:] != ids[:-1]))
        if not keep.any():
            return "", 0.0, 0.0
        best = probs[keep, ids[keep]]
        return "".join(self.chars[k] for k in ids[keep]).strip(), float(best.mean()), float(best.min())
