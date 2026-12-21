# Invoice extraction API: production deployment (CPU only)

A single model, run locally on CPU. There are no cloud OCR or LLM APIs, and nothing touches the network at runtime.
You send an invoice (PDF, photo, scan or screenshot) and get back 12 customer and vehicle fields as JSON.

## 1. What runs

| Part | Detail |
|---|---|
| Model config | `hybrid_intel_fast` |
| Digital PDFs | Text is read directly from the PDF (PyMuPDF), about 0.1 s, with no OCR |
| Photos / scans / screenshots | PP-OCRv6 tiny detection + recognition, page-orientation classifier, deskew/contrast. Recognition batch is 6 |
| Field extraction | Spatial rules engine (`automotive_extractor.py`), about 0.05 s |
| Model files | `models/official_models/` (13 MB total, bundled, so the server needs no download) |
| Server | `invoice_ocr.server` (aiohttp). One warm single-thread OCR worker process per vCPU, plus a separate fast lane for digital PDFs. Web page at `/`. Every result is saved as `.json` + `.md` |

Model files (SHA-256 of `inference.pdiparams`):

| Model | SHA-256 |
|---|---|
| PP-OCRv6_tiny_det | `853f7ed317d4f2f80de646842e5bbc32f9d39c601562cbe466cda42e4bafb1b1` |
| PP-OCRv6_tiny_rec | `bb2f8f54d1e25f28c71b6fa4fe23f5940e159cae27fbee96155c99f822156e57` |
| PP-LCNet_x1_0_doc_ori | `e8d6e7c5d264507e40e58a655779059d616b20d7441ea22047d829eb3931989c` |

Fields returned: customer mobile, PAN, full/first/last name, address, pincode, email, vehicle make/model,
chassis number, engine number and fuel type. It also returns GST invoice fields (invoice number/date, GSTINs, totals) under `other_fields`.

## 2. Measured performance

Measured on an Intel i5-12400 (6 cores / 12 threads, 32 GB). The test set was 56 requests from the 28 hand-verified
real invoices, which is 16 digital PDFs and 40 photos/scans.

**One request at a time (idle server):** digital PDF about 0.09 s, photo/scan 1.6–3 s.

**Many requests at once, compared across worker layouts** (50 concurrent):

| Workers × threads | Invoices / min | p50 | p95 | Accuracy |
|---|---|---|---|---|
| 1 × 6 (old single-process style) | 36 | 23.7 s | 86.9 s | 87.2% |
| 3 × 2 | 86 | 11.2 s | 36.8 s | 87.2% |
| 6 × 1 | 131 | 8.7 s | 25.0 s | 87.2% |
| **12 × 1 (auto default here)** | **158** | **8.7 s** | **19.8 s** | **87.2%** |

**10 concurrent requests** with the default layout: 150 invoices/min, p50 4.1 s, p95 7.3 s, max 7.5 s.

Accuracy here is strict exact-match over 12 fields on the verified set, measured before the vehicle-model cleanup (now 87.5%). The extra workers change speed only, never results.

### Sizing the VPS

Each OCR invoice costs a fixed amount of CPU time. When 50 arrive at the same instant, the last one finishes after
roughly `50 × (CPU time per invoice) ÷ vCPUs`. More vCPUs is the only way to make a burst of 50 finish sooner.
Rough guide (linear scaling from the measurements above; VPS vCPUs vary, so run the load test in §6 on your box):

| VPS | RAM | Invoices / min (approx) | Burst of 50 photos: last one done in about |
|---|---|---|---|
| 4 vCPU | 8 GB | 45–55 | 60 s |
| 8 vCPU | 16 GB | 90–105 | 30 s |
| 16 vCPU | 24 GB | 180–210 | 15 s |
| 32 vCPU | 40 GB | 350–400 | 8 s |

Each worker needs about 0.85 GB RAM, and the main process about 0.15 GB. Digital PDFs barely load the CPU. Use dedicated-CPU
(not shared/burstable) instances, x86_64 with AVX2.

## 3. Install option A: Docker (recommended)

```bash
# on your machine, from the repo root
docker build -f deploy/Dockerfile -t invoice-ocr:1.0 .

# on the VPS
docker run -d --name invoice-ocr --restart unless-stopped \
  -p 127.0.0.1:8000:8000 \
  -e OCR_API_KEY=$(openssl rand -hex 24) \
  -v /srv/invoice-ocr/results:/opt/invoice-ocr/results \
  invoice-ocr:1.0
docker logs -f invoice-ocr         # wait for "Workers warm ... Serving on ..."
```

Optional environment variables: `OCR_WORKERS` (0 = auto), `OCR_MAX_PENDING` (default 200). Results are stored in the mounted `results` volume.
Put nginx (§5) in front for HTTPS.

## 4. Install option B: directly on Ubuntu 22.04 / 24.04 (systemd)

Clone the repo on the server, then:

```bash
sudo bash deploy/install_ubuntu.sh
```

The script does the following:

1. Installs Python 3.11, nginx and the system libraries (`libgl1 libglib2.0-0 libgomp1`).
2. Creates `/opt/invoice-ocr/.venv` and installs the exact pinned libraries:
   - `paddlepaddle==3.2.2` (CPU wheel from the official PaddlePaddle CPU index)
   - everything in [`requirements.txt`](../requirements.txt): `paddleocr 3.8.0`, `paddlex 3.8.0`,
     `opencv-contrib-python 4.10.0.84`, `numpy 2.3.5`, `pillow 13.0.0`, `pymupdf 2.2`, `pypdfium2 5.15.2`,
     `pyclipper 1.4.0`, `shapely 2.2.0`, `psutil 7.2.2`, `aiohttp 3.14.5`
3. Installs and starts the `invoice-ocr` systemd service, using the bundled models via `PADDLE_PDX_CACHE_HOME`.
4. Generates an API key and prints it at the end.
5. Installs the nginx site.

Day-to-day commands:

```bash
sudo systemctl status invoice-ocr
journalctl -u invoice-ocr -f
sudo systemctl restart invoice-ocr        # after code updates
```

Manual run (any OS, for testing):

```bash
python -m invoice_ocr serve --host 127.0.0.1 --port 8000
#   --workers N --max-pending 200 --max-upload-mb 25 --timeout 120 --results-dir results
```

## 5. HTTPS with nginx

Edit `server_name` in [`deploy/nginx-invoice-ocr.conf`](../deploy/nginx-invoice-ocr.conf), then:

```bash
sudo certbot --nginx -d ocr.yourdomain.com
```

nginx buffers uploads (25 MB limit) so workers only receive complete files. The app itself listens on 127.0.0.1 only.

## 6. Using the API

All `/v1/*` calls need the header `X-API-Key` when `OCR_API_KEY` is set.

**One invoice**

```bash
curl -H "X-API-Key: $KEY" -F "file=@invoice.jpg" https://ocr.yourdomain.com/v1/extract
```

**Many invoices in one call** (processed in parallel across workers)

```bash
curl -H "X-API-Key: $KEY" -F "files=@a.pdf" -F "files=@b.jpg" -F "files=@c.png" \
     https://ocr.yourdomain.com/v1/extract-batch
```

**Python client**

```python
import requests
r = requests.post("https://ocr.yourdomain.com/v1/extract",
                  headers={"X-API-Key": KEY},
                  files={"file": open("invoice.jpg", "rb")}, timeout=180)
data = r.json()
print(data["quality"], {k: v["value"] for k, v in data["fields"].items()})
```

**Response (shortened)**

```json
{
  "ok": true, "status": "ok", "route": "ocr", "page_count": 1,
  "quality": "complete",                      // complete | partial | review_needed
  "missing_core_fields": [],
  "fields": {
    "customer_name":  {"label": "Customer Name (Full)", "value": "Kishore S P", "confidence": 0.98},
    "chassis_number": {"label": "Chassis Number", "value": "YV12ZELA3VS201395", "confidence": 0.99},
    "...": "..."
  },
  "other_fields": {"invoice_number": "...", "invoice_date": "..."},
  "validation": {"...": "..."},
  "timings": {"pipeline_s": 1.62, "extract_s": 0.04, "queue_wait_s": 0.0, "total_s": 1.65}
}
```

| HTTP | Meaning |
|---|---|
| 200 | Processed. Check `ok`, `quality` and `missing_core_fields` |
| 400 | No file / not multipart |
| 401 | Missing or wrong `X-API-Key` |
| 415 | Unsupported file type (allowed: pdf, png, jpg, jpeg, webp, bmp, tif, tiff) |
| 503 | Queue full (`max_pending` jobs already waiting). Retry after the `Retry-After` seconds |

Add `?debug=1` to get the OCR text of every page.

**Health check:** `GET /health` (no key needed). It reports workers, queue depth and counters
(served, native_pdf, ocr, rejected_busy, errors, pool_restarts).

**Load test your VPS:**

```bash
python -m invoice_ocr.loadtest --url https://ocr.yourdomain.com --api-key $KEY \
       --dir /path/to/sample_invoices --concurrency 50 --total 100
```

## 7. Operating notes

- **Startup:** workers load and warm up before the port opens, which takes about 5–10 s. The first request is already fast.
- **Crash safety:** if a worker process dies, the pool is rebuilt automatically (`pool_restarts` in `/health`), and systemd or Docker restarts the whole service on failure.
- **Back-pressure:** past `--max-pending` jobs, new requests get 503 instead of every request slowing down. Raise it if clients prefer waiting to retrying.
- **Privacy:** uploads are written to a temporary folder only while processing and deleted right after. Extracted data is saved in `results/` (customer personal data: keep the folder private and back it up or clean it up per your policy). Nothing else is logged except counters.
- **Tuning:** set `--workers` to the vCPU count, or lower if RAM is short (auto does this). One single-thread worker per vCPU gave the most throughput in every test.
- **Web page:** open `https://ocr.yourdomain.com/` and enter the API key in the top-right box once (it is remembered in the browser).

## 8. Known limits (current accuracy work items)

- Email is almost never present or found, and fuel type is found on about a third of invoices.
- Photos are the weak spot: misses are mostly address, vehicle model, chassis number and engine number on low-quality WhatsApp or camera images.
  Use `quality` / `missing_core_fields` to send those for manual review.
- Accuracy on the 28 verified invoices: 87.5% of fields exact (digital PDFs 100%), after the vehicle-model cleanup.
