"""Full benchmark on a folder: ``python -m form20_ocr benchmark FOLDER``.

1. every file is read (total time, result quality, how often each field is filled);
2. digital forms: is any printed value missing from the output?
3. digital forms are turned into simulated scans and phone photos. Their embedded text is the answer key;
4. time per scanned form with 1, 2, 4 and 6 CPU threads.
"""

from __future__ import annotations

import collections
import io
import json
import os
import platform
import random
import re
import statistics
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

LEVELS = ("clean scan", "phone photo", "poor photo")
SKIP = {"registration_applied", "printed_on"}  # only read on digital forms
_MODEL = None


def _start() -> None:
    global _MODEL
    from .model import Form20Model

    cv2.setNumThreads(1)
    _MODEL = Form20Model(threads=1)


def _norm(v: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(v or "").upper())


def simulate(bgr: np.ndarray, level: int, rnd: random.Random) -> bytes:
    """One page as a scan (0), a phone photo (1) or a poor phone photo (2): tilt, bend, shadow, blur, noise, JPEG."""
    k = (0.15, 1.0, 1.7)[level]
    h0 = bgr.shape[0]
    pad = int(0.04 * h0)
    im = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255,) * 3 if level == 0 else (rnd.randint(60, 200),) * 3)
    h, w = im.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rnd.uniform(-2.5, 2.5) * k, 1)
    im = cv2.warpAffine(im, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    bend = rnd.uniform(0, 0.009) * h * (0 if level == 0 else k)
    im = cv2.remap(im, x, (y + bend * np.sin(2.5 * x / w + rnd.uniform(0, 3)) * (1 - 0.5 * y / h)).astype(np.float32),
                   cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    im = im * (1 - rnd.uniform(0, 0.4) * k * (x / w if rnd.random() < 0.5 else y / h))[..., None]
    s = (1750, rnd.choice([1200, 1500]), rnd.choice([1000, 1200]))[level] / h
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    im = cv2.GaussianBlur(im, (0, 0), 0.3 + rnd.uniform(0, 0.45) * k)
    im = im + np.random.default_rng(rnd.randint(0, 9999)).normal(0, 1 + rnd.uniform(0, 6) * k, im.shape)
    quality = (90, rnd.randint(50, 85), rnd.randint(35, 60))[level]
    return cv2.imencode(".jpg", np.clip(im, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def _photo_job(job: Tuple[str, int]) -> Tuple[str, int, Dict[str, Any]]:
    from PIL import Image

    path, level = job
    rnd = random.Random(f"{Path(path).name}|{level}")
    pages = [Image.open(io.BytesIO(simulate(_MODEL._render(Path(path), i), level, rnd))) for i in range(3)]
    with tempfile.TemporaryDirectory(prefix="form20_bench_") as tmp:
        f = Path(tmp) / "form.tif"
        pages[0].save(f, save_all=True, append_images=pages[1:], compression="jpeg")
        return path, level, _MODEL.extract(f)


def _printed_values_missing(job: Tuple[str, str]) -> Tuple[int, List[str]]:
    """Words printed right of a colon (or in the page-top strip) that are in no extracted field."""
    from invoice_ocr.pdf_native import extract_native_pdf_pages

    path, text = job
    total, missing = 0, []
    for page in extract_native_pdf_pages(Path(path), doc_id="b")[:3]:
        colons = [t for t in page.tokens if t.text.strip().startswith(":")]
        if not colons:
            continue
        last_y = max(t.bbox_xyxy[3] for t in colons)
        column = max(t.bbox_xyxy[0] for t in colons)
        for t in page.tokens:
            x1, y1, _, y2 = t.bbox_xyxy
            mid = (y1 + y2) / 2
            row = any(c.bbox_xyxy[0] <= x1 and c.bbox_xyxy[1] < mid < c.bbox_xyxy[3] for c in colons)
            under = x1 > column and mid < last_y + 3 * (y2 - y1)
            if not (row or under) or re.match(r"\s*(Owner|Mobile|Chassis)\b", t.text) or "ignature" in t.text or "...." in t.text:
                continue
            for word in t.text.split():
                if _norm(word):
                    total += 1
                    if _norm(word) not in text:
                        missing.append(word)
    return total, missing


def _pool(workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(workers, initializer=_start)


def _choose(forms: Dict[str, Dict[str, Any]], n: int, seed: int) -> List[str]:
    """Random forms, but first make sure rarely filled fields (tyres, axles, nominee...) are represented."""
    names = sorted(forms)
    random.Random(seed).shuffle(names)
    count: collections.Counter = collections.Counter()
    filled = {f: [k for k, v in forms[f]["form20_fields"].items() if v["value"] and k not in SKIP] for f in names}
    total = collections.Counter(k for f in names for k in filled[f])
    picked: List[str] = []
    for f in names:
        if len(picked) < n // 3 and any(total[k] < 0.2 * len(names) and count[k] < 5 for k in filled[f]):
            picked.append(f)
            count.update(filled[f])
    return picked + [f for f in names if f not in picked][: n - len(picked)]


def run(folder: Path, out: Path, workers: int, samples: int = 36, seed: int = 7) -> int:
    from .batch import batch
    from .model import Form20Model
    from .report import write_report

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if batch(folder, out, workers):
        return 1
    seconds = time.perf_counter() - t0
    results = json.loads((out / "form20.json").read_text(encoding="utf-8"))
    unique = [r for r in results if not any(n.startswith("same file as") for n in r.get("notes") or [])]
    forms = [r for r in unique if r["document_type"] == "form20" and r["ok"]]
    base = folder if folder.is_dir() else folder.parent
    digital = {str(base / r["file_name"]): r for r in forms if r["route"] == "digital"}
    scans = [str(base / r["file_name"]) for r in forms if r["route"] == "scan"]
    med = lambda v: round(statistics.median(v), 3) if v else None
    bench: Dict[str, Any] = {
        "cpu": platform.processor(), "cores": os.cpu_count(), "workers": workers,
        "files": len(results), "different_files": len(unique), "forms": len(forms), "digital": len(digital), "scans": len(scans),
        "not_form20": [r["file_name"] for r in unique if r not in forms],
        "quality": dict(collections.Counter(r["quality"] for r in unique)),
        "folder_seconds": round(seconds, 1), "digital_seconds": med([r["time_s"] for r in digital.values()]),
    }

    if digital:
        print("Checking digital forms for missed values, then simulated scans and photos ...", flush=True)
        jobs = [(f, _norm(" ".join(v["value"] or "" for v in r["form20_fields"].values()))) for f, r in digital.items()]
        chosen = _choose(digital, min(samples, len(digital)), seed)
        with _pool(workers) as pool:
            got = list(pool.map(_printed_values_missing, jobs, chunksize=8))
            shots = list(pool.map(_photo_job, [(f, lv) for lv in range(3) for f in chosen]))
        bench["printed_words"] = sum(t for t, _ in got)
        bench["printed_words_missed"] = collections.Counter(w for _, m in got for w in m).most_common(40)
        level_stats = [collections.Counter() for _ in LEVELS]
        fields: Dict[str, collections.Counter] = {}
        wrong: List[Dict[str, Any]] = []
        for path, lv, res in shots:
            flags = " ".join(res.get("flags") or [])
            for key, truth in digital[path]["form20_fields"].items():
                read = ((res.get("form20_fields") or {}).get(key) or {}).get("value")
                if key in SKIP or (truth["value"] is None and read is None):
                    continue
                good = _norm(truth["value"]) == _norm(read)
                page = f"page{(truth['page_index'] or 0) + 1}_"  # whole page marked as missing or hard to read
                axle = "tyres_and_axle" in flags and re.search("tyres|axle|gross_weight|overall|overhang", key)
                name = "correct" if good else "flagged" if key in flags or page in flags or axle or not res["ok"] else "silent"
                level_stats[lv][name] += 1
                fields.setdefault(key, collections.Counter())[name] += 1
                if not good:
                    wrong.append({"file": Path(path).name, "level": LEVELS[lv], "field": truth["label"], "true": truth["value"],
                                  "read": read, "flagged": name == "flagged",
                                  "confidence": ((res.get("form20_fields") or {}).get(key) or {}).get("confidence")})
        bench["accuracy"] = {LEVELS[i]: dict(c) for i, c in enumerate(level_stats)}
        bench["field_accuracy"] = {k: dict(c) for k, c in fields.items()}
        bench["wrong"] = wrong
        bench["simulated_forms"] = len(chosen)

    if scans:
        print("Timing scanned forms with 1, 2, 4 and 6 threads ...", flush=True)
        picked = random.Random(seed).sample(scans, min(6, len(scans)))
        bench["latency"] = {}
        for n in [n for n in (1, 2, 4, 6) if n <= (os.cpu_count() or 1)]:
            model = Form20Model(threads=n)
            model.extract(picked[0])  # warm-up
            bench["latency"][n] = med([model.extract(f)["time_s"] for f in picked])
            model.close()
    (out / "benchmark.json").write_text(json.dumps(bench, indent=1, ensure_ascii=False), encoding="utf-8")
    write_report(bench, results, out / "report.html")
    for k in ("folder_seconds", "digital_seconds", "latency", "printed_words", "printed_words_missed", "accuracy"):
        print(k, bench.get(k))
    print("Saved:", out / "report.html")
    return 0
