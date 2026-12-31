"""``python -m form20_ocr serve`` (web page + API) or ``python -m form20_ocr batch FOLDER`` (whole folder to CSV)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    half = max(1, (os.cpu_count() or 2) // 2)
    p = argparse.ArgumentParser(prog="form20_ocr", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve", help="web page and API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8020)
    s.add_argument("--threads", type=int, default=half, help="CPU threads shared by all requests")
    s.add_argument("--parallel", type=int, default=2, help="documents processed at the same time")
    b = sub.add_parser("batch", help="read a file or a whole folder")
    b.add_argument("folder", type=Path)
    b.add_argument("--out", type=Path, default=Path("results") / "form20" / "batch")
    b.add_argument("--workers", type=int, default=half)
    c = sub.add_parser("benchmark", help="read a folder and measure speed, completeness and accuracy")
    c.add_argument("folder", type=Path)
    c.add_argument("--out", type=Path, default=Path("results") / "form20" / "benchmark")
    c.add_argument("--workers", type=int, default=half)
    c.add_argument("--samples", type=int, default=36, help="digital forms turned into simulated photos")
    a = p.parse_args(argv)
    if a.command == "benchmark":
        from .benchmark import run

        return run(a.folder, a.out, a.workers, a.samples)
    if a.command == "batch":
        from .batch import batch

        return batch(a.folder, a.out, a.workers)
    from aiohttp import web

    from .model import Form20Model
    from .server import build_app

    model = Form20Model(threads=a.threads)
    print(f"Form 20 model ready. Open http://localhost:{a.port}/", flush=True)
    web.run_app(build_app(model, parallel=a.parallel), host=a.host, port=a.port, print=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
