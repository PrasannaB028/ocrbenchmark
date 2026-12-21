"""Production CPU-only invoice extraction API + web UI (one model, concurrent requests).

Architecture
------------
* **Native-PDF fast lane** (main process, thread pool): digital PDFs are answered from their embedded
  text in ~0.1 s and never wait behind image OCR jobs.
* **OCR worker pool** (N processes, 1 CPU thread each): each keeps one warm ``hybrid_intel_fast``
  pipeline. One single-thread worker per vCPU gave the highest throughput in load tests.
* **Back-pressure**: at most ``max_pending`` jobs; beyond that the API answers 503 + ``Retry-After``.
* **Storage**: every result is saved as ``<id>.json`` (all data) + ``<id>.md`` (readable report).

Everything runs locally on CPU: no cloud OCR, no LLM API, no network calls (models are bundled).

Endpoints
---------
* ``GET  /``                       web UI (upload, view, download)
* ``GET  /health``                 status, workers, queue depth, counters (no key needed)
* ``POST /v1/extract``             multipart field ``file``
* ``POST /v1/extract-batch``       multipart fields ``files`` (processed in parallel)
* ``GET  /v1/results``             recent stored results (``?limit=100``)
* ``GET  /v1/results/{id}.json``   stored full record;  ``/v1/results/{id}.md`` readable report
  Add ``?save=0`` to extract calls to skip storage.
  If env ``OCR_API_KEY`` is set, every ``/v1/*`` endpoint requires header ``X-API-Key``.
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import shutil
import statistics
import tempfile
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .model_config import MODEL_ID

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".pdf"}

FIELD_LABELS = {
    "customer_mobile": "Customer Mobile Number",
    "pan_number": "PAN Number",
    "customer_name": "Customer Name (Full)",
    "customer_first_name": "First Name",
    "customer_last_name": "Last Name",
    "address": "Address",
    "pincode": "Pincode",
    "email": "Email",
    "vehicle_make_model": "Vehicle Make / Model",
    "chassis_number": "Chassis Number",
    "engine_number": "Engine Number",
    "fuel_type": "Fuel Type",
}
CORE_FIELDS = ("customer_name", "pan_number", "chassis_number", "engine_number", "vehicle_make_model", "pincode")


def use_bundled_models() -> str:
    """Point PaddleX at the repo's bundled model folder unless the operator set one."""
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(DEFAULT_MODELS_DIR))
    return os.environ["PADDLE_PDX_CACHE_HOME"]


# --------------------------------------------------------------------------------------------
# Result builder (shared by the fast lane and OCR workers)
# --------------------------------------------------------------------------------------------
def _format_check(key: str, value: Optional[str]) -> Optional[bool]:
    from .validators import validate_chassis_vin, validate_mobile, validate_pan, validate_pincode

    if not value:
        return None
    checks = {
        "pan_number": validate_pan,
        "customer_mobile": validate_mobile,
        "pincode": validate_pincode,
        "chassis_number": validate_chassis_vin,
    }
    fn = checks.get(key)
    return bool(fn(value)) if fn else None


def build_result(pages: List[Any], *, route_default: str, pipeline_s: float) -> Dict[str, Any]:
    from .extractor import extract_invoice_fields
    from .validators import validate_invoice_extraction

    t0 = time.perf_counter()
    extracted = extract_invoice_fields(pages)
    validation = validate_invoice_extraction(extracted["fields"], extracted["line_items"])
    extract_s = time.perf_counter() - t0

    values = extracted["fields"]
    evidence = extracted["evidence"]
    fields: Dict[str, Any] = {}
    for key, label in FIELD_LABELS.items():
        ev = evidence.get(key) or {}
        conf = ev.get("confidence")
        fields[key] = {
            "label": label,
            "value": values.get(key),
            "confidence": round(float(conf), 4) if conf is not None else None,
            "format_valid": _format_check(key, values.get(key)),
            "method": ev.get("method") or None,
            "source_text": ev.get("raw_text"),
            "page_index": ev.get("page_index"),
        }

    statuses = {p.status for p in pages}
    status = "ok" if "ok" in statuses else (pages[0].status if pages else "error")
    ok_routes = [p.route_used for p in pages if p.status == "ok"]
    route = ok_routes[0] if ok_routes else (pages[0].route_used if pages else route_default)
    missing_core = [k for k in CORE_FIELDS if not values.get(k)]
    confs = [t.confidence for p in pages for t in p.tokens if t.confidence is not None]

    out: Dict[str, Any] = {
        "ok": status == "ok",
        "status": status,
        "route": "native_pdf" if route.endswith("native_pdf") else "ocr",
        "route_detail": route,
        "page_count": len(pages),
        "quality": "complete" if not missing_core else ("partial" if len(missing_core) <= 2 else "review_needed"),
        "missing_core_fields": missing_core,
        "mean_ocr_confidence": round(statistics.mean(confs), 4) if confs else None,
        "fields": fields,
        "other_fields": {k: v for k, v in values.items() if k not in FIELD_LABELS},
        "other_fields_evidence": {
            k: {"value": e.get("value"), "confidence": e.get("confidence"), "method": e.get("method"), "source_text": e.get("raw_text")}
            for k, e in evidence.items()
            if k not in FIELD_LABELS
        },
        "line_items": extracted["line_items"],
        "validation": validation,
        "timings": {
            "render_s": round(sum(float(p.render_s or 0) for p in pages), 4),
            "ocr_s": round(sum(float(p.model_predict_s or 0) for p in pages), 4),
            "pipeline_s": round(pipeline_s, 4),
            "extract_s": round(extract_s, 4),
        },
        "pages": [
            {
                "page_index": p.page_index,
                "status": p.status,
                "image_width": p.image_width,
                "image_height": p.image_height,
                "token_count": len(p.tokens),
                "raw_text": p.raw_text,
            }
            for p in pages
        ],
    }
    errors = [p.error_message for p in pages if p.error_message and p.status != "ok"]
    if errors and status != "ok":
        out["error"] = "; ".join(errors)[:500]
    return out


def _record(path: Path):
    from .schemas import DocumentRecord

    return DocumentRecord(
        doc_id=f"req_{uuid.uuid4().hex[:10]}", file_path=str(path), doc_type="live", supplier_group="api", split="live"
    )


# --------------------------------------------------------------------------------------------
# OCR worker process
# --------------------------------------------------------------------------------------------
_W_ADAPTER = None


def _make_warmup_image(path: Path) -> None:
    """Synthetic invoice-like page so oneDNN kernels for det + rec are compiled before traffic."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (1240, 1754), "white")
    d = ImageDraw.Draw(img)
    y = 60
    for i in range(40):
        d.text((60, y), f"CUSTOMER NAME : SAMPLE {i}  PAN ABCDE1234F  CHASSIS MA1XX2XXXXX{i:05d}", fill="black")
        y += 40
    img.save(path)


def _worker_init(threads: int, offline: bool) -> None:
    global _W_ADAPTER
    from .env_guard import enforce_cpu_env

    use_bundled_models()
    enforce_cpu_env(cpu_threads=threads, enable_mkldnn=True, offline=offline)
    from .model_config import create_production_adapter

    adapter = create_production_adapter(threads, offline=offline)
    adapter.initialize()
    tmp = Path(tempfile.mkdtemp(prefix="ocr_warm_"))
    try:
        img = tmp / "warm.png"
        _make_warmup_image(img)
        for _ in range(2):
            adapter.predict_document(_record(img))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    _W_ADAPTER = adapter


def _worker_ping(_i: int = 0) -> int:
    time.sleep(0.2)  # hold the worker briefly so pings spread across all processes
    return os.getpid()


def _worker_extract(path_str: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    pages = _W_ADAPTER.predict_document(_record(Path(path_str)))
    res = build_result(pages, route_default=MODEL_ID, pipeline_s=time.perf_counter() - t0)
    res["worker_pid"] = os.getpid()
    return res


# --------------------------------------------------------------------------------------------
# Engine: fast lane + process pool + back-pressure
# --------------------------------------------------------------------------------------------
class ExtractionEngine:
    def __init__(
        self,
        *,
        workers: int,
        threads_per_worker: int = 1,
        max_pending: int = 200,
        offline: bool = True,
        fast_lane_threads: int = 4,
    ) -> None:
        self.workers = workers
        self.threads = threads_per_worker
        self.max_pending = max_pending
        self.offline = offline
        self.worker_pids: List[int] = []
        self._pending = 0
        self._lock = threading.Lock()
        self._pool: Optional[ProcessPoolExecutor] = None
        self._fast = ThreadPoolExecutor(max_workers=fast_lane_threads, thread_name_prefix="native_pdf")
        self.stats = {"served": 0, "native_pdf": 0, "ocr": 0, "rejected_busy": 0, "errors": 0, "pool_restarts": 0}
        from .adapters.base import ModelConfigSpec
        from .adapters.native_pdf_adapter import NativePDFAdapter

        self._native = NativePDFAdapter(ModelConfigSpec(config_id="native_pdf", adapter_type="native_pdf", dpi=150))
        self._native.initialize()

    def start(self) -> float:
        t0 = time.perf_counter()
        self._pool = ProcessPoolExecutor(
            max_workers=self.workers,
            mp_context=mp.get_context("spawn"),
            initializer=_worker_init,
            initargs=(self.threads, self.offline),
        )
        # Force every worker to spawn + load + warm up before accepting traffic.
        pids: set = set()
        for _ in range(10):
            pids |= set(self._pool.map(_worker_ping, range(self.workers * 2)))
            if len(pids) >= self.workers:
                break
        self.worker_pids = sorted(pids)
        return time.perf_counter() - t0

    def _restart_pool(self) -> None:
        old = self._pool
        self.stats["pool_restarts"] += 1
        try:
            if old is not None:
                old.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        self.start()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
        self._fast.shutdown(wait=True)

    @property
    def pending(self) -> int:
        return self._pending

    def try_acquire(self) -> bool:
        with self._lock:
            if self._pending >= self.max_pending:
                self.stats["rejected_busy"] += 1
                return False
            self._pending += 1
            return True

    def release(self) -> None:
        with self._lock:
            self._pending -= 1

    def _native_try(self, path: Path) -> Optional[Dict[str, Any]]:
        from .adapters.hybrid_adapter import native_route_accepts

        t0 = time.perf_counter()
        pages = self._native.predict_document(_record(path))
        if native_route_accepts(pages):
            pages = [p for p in pages if p.status == "ok"] or pages
            return build_result(pages, route_default="native_pdf", pipeline_s=time.perf_counter() - t0)
        if pages and any(p.status == "error" for p in pages):  # corrupt / password-protected PDF
            return build_result(pages, route_default="native_pdf", pipeline_s=time.perf_counter() - t0)
        return None

    async def extract(self, path: Path) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()
        if path.suffix.lower() == ".pdf":
            res = await loop.run_in_executor(self._fast, self._native_try, path)
            if res is not None:
                self.stats["native_pdf"] += 1
                res["timings"]["queue_wait_s"] = 0.0
                res["timings"]["total_s"] = round(time.perf_counter() - t0, 4)
                return res
        submit_t = time.perf_counter()
        try:
            res = await loop.run_in_executor(self._pool, _worker_extract, str(path))
        except BrokenProcessPool:
            await loop.run_in_executor(None, self._restart_pool)
            res = await loop.run_in_executor(self._pool, _worker_extract, str(path))
        self.stats["ocr"] += 1
        t = res["timings"]
        t["queue_wait_s"] = round(max(0.0, (time.perf_counter() - submit_t) - t["pipeline_s"] - t["extract_s"]), 4)
        t["total_s"] = round(time.perf_counter() - t0, 4)
        return res


# --------------------------------------------------------------------------------------------
# HTTP layer
# --------------------------------------------------------------------------------------------
def build_app(
    engine: ExtractionEngine,
    *,
    results_dir: Optional[Path] = None,
    max_upload_mb: int = 25,
    request_timeout_s: float = 120.0,
):
    from aiohttp import web

    from .storage import ResultStore, new_result_id

    store = ResultStore(results_dir or Path(os.environ.get("OCR_RESULTS_DIR", PROJECT_ROOT / "results")))
    api_key = os.environ.get("OCR_API_KEY", "").strip()

    @web.middleware
    async def auth(request: "web.Request", handler: Any) -> "web.StreamResponse":
        # UI page and /health stay open; /v1/* needs X-API-Key when OCR_API_KEY is set.
        if api_key and request.path.startswith("/v1/"):
            import hmac

            if not hmac.compare_digest(request.headers.get("X-API-Key", ""), api_key):
                return web.json_response({"ok": False, "error": "unauthorized"}, status=401)
        return await handler(request)

    app = web.Application(client_max_size=max_upload_mb * 1024 * 1024, middlewares=[auth])

    async def _read_files(request: "web.Request", names: Tuple[str, ...]) -> List[Tuple[str, bytes]]:
        reader = await request.multipart()
        files: List[Tuple[str, bytes]] = []
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.name in names:
                data = await part.read(decode=False)
                if data:
                    files.append((Path(part.filename or "upload.bin").name, bytes(data)))
        return files

    async def _process_one(name: str, data: bytes, tmp_dir: Path, save: bool) -> Dict[str, Any]:
        ext = Path(name).suffix.lower()
        if ext not in SUPPORTED_EXTS:
            return {"ok": False, "file_name": name, "error": f"unsupported extension {ext!r}"}
        if not engine.try_acquire():
            return {"ok": False, "file_name": name, "error": "server_busy", "retry_after_s": 2}
        path = tmp_dir / f"{uuid.uuid4().hex}{ext}"
        try:
            path.write_bytes(data)
            res = await asyncio.wait_for(engine.extract(path), timeout=request_timeout_s)
            engine.stats["served"] += 1
        except asyncio.TimeoutError:
            engine.stats["errors"] += 1
            res = {"ok": False, "status": "timeout", "error": f"timeout_after_{request_timeout_s:.0f}s"}
        except Exception as exc:  # never leak a stack trace to clients
            engine.stats["errors"] += 1
            res = {"ok": False, "status": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}
        finally:
            engine.release()
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        rec = {
            "result_id": new_result_id(),
            "processed_at": datetime.now().isoformat(timespec="seconds"),
            "file_name": name,
            "file_size_bytes": len(data),
            "model": MODEL_ID,
            **res,
        }
        if save:
            try:
                await asyncio.get_running_loop().run_in_executor(None, store.save, rec)
                rec["saved"] = True
            except OSError as exc:
                rec["saved"] = False
                rec["save_error"] = str(exc)[:200]
        return rec

    async def index(_request: "web.Request") -> "web.Response":
        return web.FileResponse(STATIC_DIR / "index.html")

    async def health(_request: "web.Request") -> "web.Response":
        return web.json_response(
            {
                "status": "ok",
                "device": "cpu",
                "offline": engine.offline,
                "model": MODEL_ID,
                "workers": engine.workers,
                "threads_per_worker": engine.threads,
                "pending": engine.pending,
                "max_pending": engine.max_pending,
                "api_key_required": bool(api_key),
                "stats": engine.stats,
            }
        )

    def _save_flag(request: "web.Request") -> bool:
        return request.query.get("save", "1") not in {"0", "false", "no"}

    async def extract(request: "web.Request") -> "web.Response":
        try:
            files = await _read_files(request, ("file",))
        except Exception:
            return web.json_response({"ok": False, "error": "expected multipart/form-data with field 'file'"}, status=400)
        if not files:
            return web.json_response({"ok": False, "error": "no non-empty file in field 'file'"}, status=400)
        tmp_dir = Path(tempfile.mkdtemp(prefix="inv_api_"))
        try:
            res = await _process_one(files[0][0], files[0][1], tmp_dir, _save_flag(request))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if res.get("error") == "server_busy":
            return web.json_response(res, status=503, headers={"Retry-After": "2"})
        if "unsupported extension" in str(res.get("error")):
            return web.json_response(res, status=415)
        return web.json_response(res)

    async def extract_batch(request: "web.Request") -> "web.Response":
        t0 = time.perf_counter()
        try:
            files = await _read_files(request, ("files", "file"))
        except Exception:
            return web.json_response({"ok": False, "error": "expected multipart/form-data with field 'files'"}, status=400)
        if not files:
            return web.json_response({"ok": False, "error": "no files"}, status=400)
        tmp_dir = Path(tempfile.mkdtemp(prefix="inv_api_"))
        try:
            save = _save_flag(request)
            results = await asyncio.gather(*(_process_one(n, d, tmp_dir, save) for n, d in files))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        return web.json_response(
            {"ok": all(r.get("ok") for r in results), "count": len(results), "wall_s": round(time.perf_counter() - t0, 4), "results": results}
        )

    async def list_results(request: "web.Request") -> "web.Response":
        try:
            limit = max(1, min(1000, int(request.query.get("limit", "100"))))
        except ValueError:
            limit = 100
        return web.json_response({"ok": True, "results": store.list(limit)})

    async def get_result(request: "web.Request") -> "web.StreamResponse":
        p = store.path_for(request.match_info["rid"], request.match_info["ext"])
        if p is None:
            return web.json_response({"ok": False, "error": "not found"}, status=404)
        ctype = "application/json" if p.suffix == ".json" else "text/markdown"
        return web.Response(
            body=p.read_bytes(),
            content_type=ctype,
            charset="utf-8",
            headers={"Content-Disposition": f'attachment; filename="{p.name}"'},
        )

    async def on_cleanup(_app: "web.Application") -> None:
        engine.close()

    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/", index)
    app.router.add_get("/health", health)
    app.router.add_post("/v1/extract", extract)
    app.router.add_post("/v1/extract-batch", extract_batch)
    app.router.add_get("/v1/results", list_results)
    app.router.add_get(r"/v1/results/{rid}.{ext:json|md}", get_result)
    return app


WORKER_RAM_GB = 0.9  # measured ~0.83 GB RSS per warm worker after load


def default_layout(cpus: Optional[int] = None, ram_gb: Optional[float] = None) -> Tuple[int, int]:
    """Workers x threads for maximum throughput.

    Measured on i5-12400 (6C/12T), 56 requests at 50 concurrency: 1x6 = 36/min, 2x3 = 65/min,
    3x2 = 86/min, 6x1 = 131/min, 12x1 = 158/min. One single-threaded worker per logical CPU wins;
    the worker count is capped so all workers fit in RAM (leaving ~1.5 GB for OS + main process).
    """
    import psutil

    cpus = cpus or psutil.cpu_count(logical=True) or os.cpu_count() or 1
    ram_gb = ram_gb or psutil.virtual_memory().total / 2**30
    ram_cap = max(1, int((ram_gb - 1.5) // WORKER_RAM_GB))
    return max(1, min(cpus, ram_cap)), 1


def serve(
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    workers: Optional[int] = None,
    threads_per_worker: Optional[int] = None,
    max_pending: int = 200,
    max_upload_mb: int = 25,
    request_timeout_s: float = 120.0,
    results_dir: Optional[str] = None,
    offline: bool = True,
) -> None:
    from aiohttp import web

    from .env_guard import enforce_cpu_env

    models_dir = use_bundled_models()
    auto_w, auto_t = default_layout()
    w = workers or auto_w
    t = threads_per_worker or auto_t
    enforce_cpu_env(cpu_threads=t, enable_mkldnn=True, offline=offline)
    engine = ExtractionEngine(workers=w, threads_per_worker=t, max_pending=max_pending, offline=offline)
    print(f"Starting {w} OCR worker(s) x {t} thread(s), model={MODEL_ID}, models={models_dir} (CPU only) ...", flush=True)
    warm_s = engine.start()
    rdir = Path(results_dir) if results_dir else None
    app = build_app(engine, results_dir=rdir, max_upload_mb=max_upload_mb, request_timeout_s=request_timeout_s)
    shown = "localhost" if host in {"0.0.0.0", "127.0.0.1"} else host
    print(f"Workers warm in {warm_s:.1f}s. Open http://{shown}:{port}/  (API: POST /v1/extract)", flush=True)
    web.run_app(app, host=host, port=port, print=None)
