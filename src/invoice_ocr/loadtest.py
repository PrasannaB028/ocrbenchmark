"""Concurrent load test for the production API.

    python -m invoice_ocr.loadtest --url http://127.0.0.1:8000 --dir <folder> --concurrency 50 --total 50
    python -m invoice_ocr.loadtest ... --truth verified_truth.json   # also scores field accuracy

Sends ``--total`` requests with at most ``--concurrency`` in flight and prints latency percentiles,
throughput, route mix, and (optionally) accuracy against a truth list of {"file": ..., "truth": {...}}.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp

EXTS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _norm(v: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(v).upper()) if v else ""


def _field_ok(key: str, pred: Any, gold: Any) -> bool:
    if gold is None:
        return pred in (None, "")
    if key == "address":
        a, b = _norm(pred), _norm(gold)
        return bool(a) and (b in a or a in b)
    return _norm(pred) == _norm(gold)


def _pct(vals: List[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    k = (len(s) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


async def _one(session: aiohttp.ClientSession, url: str, path: Path, sem: asyncio.Semaphore, headers: Dict[str, str]) -> Dict[str, Any]:
    async with sem:
        data = aiohttp.FormData()
        data.add_field("file", path.read_bytes(), filename=path.name)
        t0 = time.perf_counter()
        async with session.post(f"{url}/v1/extract", data=data, headers=headers) as resp:
            body = await resp.json()
            body["_http"] = resp.status
        body["_latency_s"] = time.perf_counter() - t0
        body["_file"] = path.name
        return body


async def run(url: str, files: List[Path], concurrency: int, truth: Optional[Dict[str, Dict[str, Any]]], api_key: str = "") -> Dict[str, Any]:
    headers = {"X-API-Key": api_key} if api_key else {}
    sem = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        t0 = time.perf_counter()
        results = await asyncio.gather(*(_one(session, url, f, sem, headers) for f in files))
        wall = time.perf_counter() - t0

    lat = [r["_latency_s"] for r in results]
    ok = [r for r in results if r.get("ok")]
    by_route: Dict[str, List[float]] = {}
    for r in results:
        by_route.setdefault(r.get("route", r.get("error", "fail")), []).append(r["_latency_s"])
    summary: Dict[str, Any] = {
        "requests": len(results),
        "concurrency": concurrency,
        "ok": len(ok),
        "http_errors": sum(1 for r in results if r["_http"] != 200),
        "wall_s": round(wall, 2),
        "throughput_docs_per_s": round(len(results) / wall, 2),
        "throughput_docs_per_min": round(60 * len(results) / wall, 1),
        "latency_mean_s": round(statistics.mean(lat), 2),
        "latency_p50_s": round(_pct(lat, 50), 2),
        "latency_p95_s": round(_pct(lat, 95), 2),
        "latency_max_s": round(max(lat), 2),
        "by_route": {k: {"n": len(v), "mean_s": round(statistics.mean(v), 2), "max_s": round(max(v), 2)} for k, v in by_route.items()},
        "ocr_compute_mean_s": round(statistics.mean([r["timings"]["pipeline_s"] for r in ok if r.get("route") == "ocr"] or [0]), 2),
        "workers_used": len({r.get("worker_pid") for r in ok if r.get("worker_pid")}),
    }
    if truth:
        n = good = 0
        for r in ok:
            t = truth.get(r["_file"])
            if not t:
                continue
            for k, g in t.items():
                n += 1
                good += _field_ok(k, (r["fields"].get(k) or {}).get("value"), g)
        summary["field_accuracy_pct"] = round(100 * good / n, 2) if n else None
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--dir", type=Path, help="folder of invoices")
    ap.add_argument("--truth", type=Path, help="JSON list of {file, truth}; files resolved inside --dir")
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--total", type=int, default=0, help="number of requests (repeats files if needed)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--api-key", default="")
    a = ap.parse_args()

    truth_map = None
    if a.truth:
        items = json.loads(a.truth.read_text(encoding="utf-8"))
        truth_map = {i["file"]: i["truth"] for i in items}
        files = [a.dir / i["file"] for i in items]
    else:
        files = sorted(p for p in a.dir.iterdir() if p.suffix.lower() in EXTS)
    total = a.total or len(files)
    files = [files[i % len(files)] for i in range(total)]
    summary = asyncio.run(run(a.url.rstrip("/"), files, a.concurrency, truth_map, a.api_key))
    print(json.dumps(summary, indent=2))
    if a.out:
        a.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
