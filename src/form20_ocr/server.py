"""Form 20 web page and API. Runs on its own port, independent of the invoice server."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from aiohttp import web

from .openapi import ERRORS, spec
from .model import MAX_PAGES, MODEL_ID, SUPPORTED_EXTS, Form20Model

ROOT = Path(__file__).resolve().parents[2]


def build_app(model: Form20Model, *, parallel: int = 2, results_dir: Optional[Path] = None, max_mb: int = 25,
              max_waiting: int = 200) -> web.Application:
    api_key = os.environ.get("OCR_API_KEY", "").strip()
    gate = asyncio.Semaphore(parallel)
    results = Path(results_dir or ROOT / "results" / "form20")
    stats = {"served": 0, "waiting": 0}
    origins = {o.strip().rstrip("/") for o in os.environ.get("FORM20_ALLOWED_ORIGINS", "").split(",") if o.strip()}

    def fail(code: str, message: str, **more: Any) -> web.Response:
        return web.json_response({"ok": False, "decision": "reject", "error_code": code, "error": message, **more}, status=ERRORS[code][0],
                                 headers={"Retry-After": "2"} if code == "server_busy" else None)

    @web.middleware
    async def cors(request: web.Request, handler: Any) -> web.StreamResponse:
        """Lets the web sites named in FORM20_ALLOWED_ORIGINS call the API from the browser."""
        origin = request.headers.get("Origin", "")
        allowed = bool(origin) and ("*" in origins or origin in origins)
        if request.method == "OPTIONS" and allowed:
            res: web.StreamResponse = web.Response(status=204, headers={
                "Access-Control-Allow-Methods": "GET, POST", "Access-Control-Allow-Headers": "X-API-Key, Content-Type", "Access-Control-Max-Age": "600"})
        else:
            try:
                res = await handler(request)
            except web.HTTPException:
                raise
            except Exception:  # never send details of the server to the caller
                logging.getLogger("form20").exception("request failed")
                res = fail("internal_error", "The server could not process this request")
        if origins:
            res.headers["Vary"] = "Origin"
        if allowed:
            res.headers["Access-Control-Allow-Origin"] = origin
            res.headers["Access-Control-Expose-Headers"] = "Retry-After"
        return res

    @web.middleware
    async def auth(request: web.Request, handler: Any) -> web.StreamResponse:
        if api_key and request.path.startswith("/v1/") and not hmac.compare_digest(
            request.headers.get("X-API-Key", "").encode(), api_key.encode()
        ):
            return fail("unauthorized", "The X-API-Key header is missing or wrong")
        return await handler(request)

    def work(files: List[Tuple[str, bytes]], save: bool, expect: str) -> Dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="form20_") as tmp:
            paths = []
            for i, (name, data) in enumerate(files):
                paths.append(Path(tmp) / f"page{i}{Path(name).suffix.lower()}")
                paths[-1].write_bytes(data)
            res = model.extract(paths if len(paths) > 1 else paths[0], expect or None)
        res["file_name"] = " + ".join(name for name, _ in files)
        res["processed_at"] = datetime.now().isoformat(timespec="seconds")
        if save:
            day = results / f"{datetime.now():%Y-%m-%d}"
            day.mkdir(parents=True, exist_ok=True)
            res["result_id"] = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
            (day / f"{res['result_id']}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        return res

    async def extract(request: web.Request) -> web.Response:
        if not request.content_type.startswith("multipart/"):
            return fail("bad_request", "send the file as multipart field 'file'")
        expect = request.query.get("type", "")
        if expect not in ("", "form20", "rc", "hsrp"):
            return fail("bad_request", "type must be form20, rc or hsrp")
        files: List[Tuple[str, bytes]] = []  # several files = the pages of one document
        try:
            async for part in await request.multipart():
                if part.name == "file":
                    data = bytearray()
                    while chunk := await part.read_chunk(1 << 16):
                        data += chunk
                        if sum(len(d) for _, d in files) + len(data) > max_mb * 1024 * 1024:
                            return fail("file_too_large", f"at most {max_mb} MB for one document")
                    if data:
                        files.append((Path(part.filename or "upload").name, bytes(data)))
                    if len(files) > MAX_PAGES:
                        return fail("bad_request", f"at most {MAX_PAGES} files for one document")
        except web.HTTPRequestEntityTooLarge:
            return fail("file_too_large", f"at most {max_mb} MB for one document")
        except ValueError:
            return fail("bad_request", "the multipart body is broken")
        if not files:
            return fail("bad_request", "no file received")
        name = next((n for n, _ in files if Path(n).suffix.lower() not in SUPPORTED_EXTS), None)
        if name:
            return fail("unsupported_file_type", "unsupported file type", file_name=name)
        if stats["waiting"] >= max_waiting:
            return fail("server_busy", "Server is busy, send the file again in 2 seconds")
        stats["waiting"] += 1
        try:
            async with gate:
                res = await asyncio.to_thread(work, files, request.query.get("save", "1") != "0", expect)
        finally:
            stats["waiting"] -= 1
        stats["served"] += 1
        return web.json_response(res, status=200 if res["ok"] else ERRORS[res["error_code"]][0])

    async def index(_: web.Request) -> web.FileResponse:
        return web.FileResponse(Path(__file__).with_name("static") / "index.html")

    async def health(_: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "model": MODEL_ID, "api_key_required": bool(api_key), **stats})

    async def openapi(_: web.Request) -> web.Response:
        return web.json_response(spec(MODEL_ID))

    app = web.Application(client_max_size=max_mb * 1024 * 1024, middlewares=[cors, auth])
    app.add_routes([web.get("/", index), web.get("/health", health), web.get("/openapi.json", openapi), web.post("/v1/form20", extract)])
    return app
