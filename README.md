# Invoice OCR (CPU only)

> **Form 20 / RC / HSRP reader:** a separate reader in this repository, with its own models, web page and API (port 8020), confidence score and
> validation. Start here: **[docs/FORM20_API.md](docs/FORM20_API.md)**. Coding agents: [AGENTS.md](AGENTS.md). The rest of this page is about invoices.

Reads vehicle sale invoices (digital PDFs, scanned PDFs, phone photos, WhatsApp images, screenshots) and returns
customer and vehicle details as JSON. Everything runs **locally on CPU**: no GPU, no cloud OCR, no LLM API, and no network
access at runtime. The OCR models (13 MB) are bundled in `models/`.

It includes a web page for uploading and reviewing invoices, and an HTTP API for other systems. Every result is saved as
a `.json` file (all data) and a `.md` report (human-readable).

## What it extracts

| Group | Fields |
|---|---|
| Customer | full name, first name, last name, mobile, PAN, address, pincode, email |
| Vehicle | make / model, chassis number (VIN), engine number, fuel type |
| Invoice | invoice number, date, supplier/buyer GSTIN, taxable amount, CGST/SGST/IGST, total, line items |
| Quality | per-field confidence and format check (PAN, mobile, pincode, VIN), `quality` = complete / partial / review_needed, GSTIN checksum, arithmetic check |
| Raw | OCR text of every page, timings per stage |

## Model

There is one production configuration, `hybrid_intel_fast` ([model_config.py](src/invoice_ocr/model_config.py)):

1. **Digital PDF:** the text is read directly from the PDF. No OCR is needed, about 0.1 s.
2. **Photo / scan / screenshot:** page orientation fix → deskew + contrast → **PP-OCRv6 tiny** text detection and
   recognition (PaddleOCR 3.8, oneDNN on CPU) → about 1.5–3 s.
3. **Field extraction:** a layout-aware rules engine finds the fields from text positions, about 0.05 s.

It was chosen out of about 35 CPU configurations tested on real dealer invoices (28 hand-verified, 354 in total) as the most
accurate one that stays fast on CPU.

| Measured (Intel i5-12400, 6 cores / 12 threads) | Result |
|---|---|
| Field accuracy, 28 verified invoices (strict exact match) | 87.5% (digital PDFs 100%) |
| One photo, idle server | 1.6–3 s |
| One digital PDF | ~0.1 s |
| 10 requests at once | all done ≤ 7.5 s, ~150 invoices/min |
| 50 requests at once | ~158 invoices/min, p50 8.7 s, p95 19.8 s |
| RAM | ~0.9 GB per OCR worker |

## Quick start: Windows (test on your PC)

Requirements: Windows 10/11 x64, **Python 3.11** ([download 3.11.8](https://www.python.org/downloads/release/python-3118/)), about 3 GB of free disk.

```powershell
git clone https://github.com/PrasannaB028/ocrbenchmark.git
cd ocrbenchmark
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1     # one time, ~5 min
powershell -File scripts\run_windows.ps1                               # start
```

Wait for `Workers warm ... Open http://localhost:8000/`, then open **http://localhost:8000/** in the browser:

1. Drop one or many invoices on the page and click **Extract**.
2. Click a row to see every field, the line items, validation and OCR text.
3. Use **Download JSON / Download MD** for one invoice, or **Download all (JSON / CSV)** for the whole batch.
4. The **Saved results** tab lists everything stored on the server.

Results are written to `results/<date>/<id>.json` and `.md`, and `results/index.jsonl` keeps a history list.

## Quick start: Linux

```bash
sudo apt-get install -y python3.11 python3.11-venv libgl1 libglib2.0-0 libgomp1
python3.11 -m venv .venv
.venv/bin/pip install --upgrade pip setuptools wheel
.venv/bin/pip install paddlepaddle==3.2.2 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e . --no-deps
bash scripts/run_linux.sh            # then open http://localhost:8000/
```

## Production on a VPS

See [docs/DEPLOY.md](docs/DEPLOY.md) for Docker or a one-command Ubuntu install (systemd + nginx + HTTPS + API key),
VPS sizing and operations.

## API

All `/v1/*` endpoints need the header `X-API-Key` when the server has `OCR_API_KEY` set.

| Method | Path | What it does |
|---|---|---|
| GET | `/` | Web page |
| GET | `/health` | Workers, queue, counters (no key needed) |
| POST | `/v1/extract` | One file in multipart field `file` → full result (also saved) |
| POST | `/v1/extract-batch` | Many files in field `files` → processed in parallel |
| GET | `/v1/results?limit=100` | Recently saved results |
| GET | `/v1/results/{id}.json` / `{id}.md` | Download a saved result |

Add `?save=0` to an extract call to skip saving.

```bash
curl -H "X-API-Key: $KEY" -F "file=@invoice.jpg" http://localhost:8000/v1/extract
```

```python
import requests
r = requests.post("http://localhost:8000/v1/extract", headers={"X-API-Key": KEY},
                  files={"file": open("invoice.jpg", "rb")}, timeout=180)
d = r.json()
print(d["quality"], {k: v["value"] for k, v in d["fields"].items()})
```

Response (shortened):

```json
{
  "ok": true, "result_id": "20261221-143005-a1b2c3d4", "file_name": "invoice.jpg",
  "status": "ok", "route": "ocr", "quality": "complete", "missing_core_fields": [],
  "fields": {
    "customer_name":  {"label": "Customer Name (Full)", "value": "...", "confidence": 0.98, "format_valid": null},
    "pan_number":     {"label": "PAN Number", "value": "...", "confidence": 0.99, "format_valid": true}
  },
  "other_fields": {"invoice_number": "...", "invoice_date": "...", "gross_total": "..."},
  "line_items": [], "validation": {}, "pages": [{"raw_text": "..."}],
  "timings": {"pipeline_s": 1.62, "extract_s": 0.04, "queue_wait_s": 0.0, "total_s": 1.65}
}
```

| HTTP | Meaning |
|---|---|
| 200 | Processed. Check `ok`, `quality` and `missing_core_fields` |
| 400 | No file / not multipart |
| 401 | Missing or wrong API key |
| 415 | Unsupported file type |
| 503 | Server busy (queue full). Retry after `Retry-After` seconds (the web page does this automatically) |

## Server options

```
python -m invoice_ocr serve [--host 127.0.0.1] [--port 8000] [--workers 0] [--max-pending 200]
                            [--max-upload-mb 25] [--timeout 120] [--results-dir results]
```

| Env variable | Purpose |
|---|---|
| `OCR_API_KEY` | Require this key on `/v1/*` (always set it on a public server) |
| `OCR_RESULTS_DIR` | Where `.json`/`.md` results are stored (default `./results`) |
| `PADDLE_PDX_CACHE_HOME` | Model folder (default: the bundled `./models`) |

`--workers 0` (auto) starts one single-thread OCR worker per vCPU, capped by RAM. This layout gave the highest
throughput in load tests (3.6× faster than one multi-threaded process).

## Load test

```bash
python -m invoice_ocr.loadtest --url http://localhost:8000 --dir path/to/invoices --concurrency 50 --total 100 [--api-key KEY]
```

## Tests

```bash
python -m unittest discover -s tests -v
```

## Project layout

```
src/invoice_ocr/
  server.py              API, worker pool, back-pressure
  storage.py             .json + .md result files
  static/index.html      web page
  model_config.py        the production model configuration
  adapters/              native PDF reader, PaddleOCR wrapper, hybrid router
  extractor.py           invoice / GST fields, line items
  automotive_extractor.py customer + vehicle fields
  validators.py          PAN / GSTIN / mobile / VIN / pincode checks, arithmetic
  pdf_native.py, preprocess.py, env_guard.py, schemas.py, loadtest.py
models/official_models/  PP-OCRv6_tiny_det, PP-OCRv6_tiny_rec, PP-LCNet_x1_0_doc_ori
deploy/                  Dockerfile, systemd unit, nginx config, Ubuntu installer
scripts/                 Windows / Linux setup and run scripts
tests/                   unit tests (no real customer data)
```

## Data and privacy

- Uploaded files are deleted right after processing. Only the extracted data is saved, in `results/`.
- `results/` contains customer personal data (names, PAN, mobile, address). It is git-ignored. Restrict access to it on the
  server, and set a retention/cleanup policy that fits your business.
- Never commit real invoices. `*.pdf`/`*.jpg`/`*.png` files are git-ignored.

## Known limits

- Email is rarely present on these invoices. Fuel type is found on about a third of them.
- The weakest inputs are low-quality WhatsApp or camera photos: misses are mostly address, vehicle model, chassis and engine number.
  Use `quality` and `missing_core_fields` to route those to manual review.

## Licenses

The bundled models are from PaddleOCR / PaddleX (Apache-2.0).
