"""Command line: ``python -m invoice_ocr serve`` (see ``--help``)."""

from __future__ import annotations

import argparse
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="invoice_ocr", description="CPU-only invoice extraction server")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("serve", help="start the API + web UI")
    s.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to listen on all interfaces")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--workers", type=int, default=0, help="OCR worker processes (0 = auto: one per vCPU, RAM-capped)")
    s.add_argument("--threads", type=int, default=0, help="CPU threads per worker (0 = auto: 1)")
    s.add_argument("--max-pending", type=int, default=200, help="queued jobs before answering 503")
    s.add_argument("--max-upload-mb", type=int, default=25)
    s.add_argument("--timeout", type=float, default=120.0, help="per-document timeout (s)")
    s.add_argument("--results-dir", default="", help="where .json/.md results are stored (default ./results)")
    a = p.parse_args(argv)

    if a.command == "serve":
        from .server import serve

        serve(
            host=a.host,
            port=a.port,
            workers=a.workers or None,
            threads_per_worker=a.threads or None,
            max_pending=a.max_pending,
            max_upload_mb=a.max_upload_mb,
            request_timeout_s=a.timeout,
            results_dir=a.results_dir or None,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
