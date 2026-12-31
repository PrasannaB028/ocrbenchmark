# Form 20 / RC / HSRP API: guide for developers and agents

Send a PDF or photo and get the vehicle and owner details as JSON, with a confidence score and validation.
Only **Form 20, RC and HSRP** are accepted; every other document returns an error. Runs offline on CPU.

## 1. Start the server

Needs Python 3.11. PaddlePaddle is not needed for this reader. The models come with the repository.

Windows:

```powershell
git clone https://github.com/PrasannaB028/ocrbenchmark.git
cd ocrbenchmark
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-form20.txt
powershell -ExecutionPolicy Bypass -File scripts\run_form20.ps1
```

Linux (needs `libgl1` and `libglib2.0-0`):

```bash
git clone https://github.com/PrasannaB028/ocrbenchmark.git && cd ocrbenchmark
python3.11 -m venv .venv && .venv/bin/pip install -r requirements-form20.txt
PYTHONPATH=src .venv/bin/python -m form20_ocr serve --port 8020
```

| Address | What it is |
|---|---|
| `http://localhost:8020/` | Web page to test files by hand |
| `http://localhost:8020/openapi.json` | Full API description: import it in Postman, a client generator or an agent |
| `http://localhost:8020/health` | Ready check |

| Setting | Purpose |
|---|---|
| `OCR_API_KEY` | Callers must send this key in the `X-API-Key` header. Always set it when other computers can reach the server |
| `FORM20_ALLOWED_ORIGINS` | Web sites that may call the API from the browser, separated by commas, e.g. `http://localhost:3000` |
| `--host 0.0.0.0` | Accept other computers (default: only this computer). Put HTTPS in front of it |
| `--threads`, `--parallel` | CPU threads, and documents read at the same time (default 2) |

## 2. Send a document

`POST /v1/form20`, `multipart/form-data`, field name `file`.

- Repeat `file` for the page photos of **one** form. Send different documents in separate requests.
- `?type=form20` accepts only Form 20 (also `rc`, `hsrp`). Without it all three are accepted.
- `?save=0` does not keep the result on the server. By default it is saved in `results/form20/<date>/`.
- PDF, JPG, PNG, WEBP, HEIC, BMP, TIFF, GIF. At most 25 MB and 12 files; only the first 12 pages are read.

```bash
curl -F "file=@form20.pdf" "http://localhost:8020/v1/form20?type=form20&save=0"
```

Python back end:

```python
import requests

with open("form20.pdf", "rb") as f:
    r = requests.post("http://localhost:8020/v1/form20", params={"type": "form20", "save": "0"},
                      files={"file": f}, headers={"X-API-Key": KEY}, timeout=120)
d = r.json()
if not d["ok"]:
    raise ValueError(f"{d['error_code']}: {d['error']}")
values = {k: f["value"] for k, f in d["rc_details"].items()}
to_check = [k for k, f in d["rc_details"].items() if f["needs_check"]]
```

JavaScript front end:

```js
const body = new FormData();
for (const file of input.files) body.append("file", file); // the pages of one form
const res = await fetch("http://localhost:8020/v1/form20?type=form20&save=0", { method: "POST", body });
const d = await res.json();
if (!d.ok) showError(d.error);
else for (const [key, f] of Object.entries(d.rc_details)) fillInput(key, f.value ?? "", { highlight: f.needs_check });
```

Do not set `Content-Type` yourself. Do not put the API key in front-end code: anyone can read it there. On a public site, let your own
back end call this API.

## 3. The result

Made-up example, shortened:

```json
{
  "ok": true,
  "document_type": "form20",
  "decision": "check",
  "confidence": {"score": 0.9712, "lowest_score": 0.7805, "lowest_field": "engine_number"},
  "validation": {"valid": true, "errors": []},
  "flags": ["low_confidence_engine_number"],
  "rc_details": {
    "name":          {"label": "Name", "value": "ASHA KUMARI R", "confidence": 0.9981, "needs_check": false, "status": "found", "page_index": 0},
    "city":          {"label": "City / District", "value": "Karur", "confidence": 0.9964, "needs_check": false, "status": "found", "page_index": 0},
    "engine_number": {"label": "Engine No.", "value": "K12TEST00001", "confidence": 0.7805, "needs_check": true, "status": "found", "page_index": 0}
  },
  "form20_fields": {"pan_number": {"label": "PAN number", "number": "6", "value": null, "confidence": null, "needs_check": false}}
}
```

| `decision` | Meaning | What your app should do |
|---|---|---|
| `accept` | Every check passed and nothing is marked | Use the values |
| `check` | Something is unsure, missing or invalid | Show the `needs_check` fields to a person |
| `reject` | Refused or unreadable (`ok` is `false`) | Show `error` |

**Confidence**

- Every field has `confidence` from 0 to 1. It is `null` when the field is empty.
- The document `score` is the average over the required fields. A missing required field counts as 0.
- Use `decision` and `needs_check` to decide, not a limit of your own on `score`: an average can hide one bad field, so see `lowest_field` too.
- It says how sure the reader is; it is not a guarantee. On very poor photos about 1 value in 100 is wrong without a mark. Clear photos avoid this.
- Digital PDFs have text inside, so their confidence is about 1.

**Validation** checks that required values are present, and the format of chassis, engine and registration numbers and PAN, that the pincode
belongs to the state, and that the insurance dates are in order. It does not ask any government database.

| Document | Groups in the result | Required fields |
|---|---|---|
| `form20` | `rc_details` (short, RC style) and `form20_fields` (every item on the form) | name, address, city, state, pincode, chassis_number, engine_number, maker_name, model_name |
| `rc` | `rc_details` | registration_number, name, chassis_number, engine_number |
| `hsrp` | `hsrp_details` | registration_number |

All field names with their meaning are in `/openapi.json`. Items that Form 20 does not have (such as the registration number) have
`"status": "not_in_form20"` in `rc_details`.

## 4. Errors

Errors always look like `{"ok": false, "decision": "reject", "error_code": "...", "error": "message for the user"}`.

| HTTP | `error_code` | Meaning |
|---|---|---|
| 422 | `unsupported_document` | Not a Form 20, RC or HSRP |
| 422 | `wrong_document` | Not the document asked for with `?type=` |
| 422 | `incomplete_form20` | Only the last page of a Form 20 was sent |
| 422 | `empty_form20` | The form is blank or cannot be read |
| 422 | `unreadable_file` | Damaged or locked file |
| 400 | `bad_request` | No file, too many files or a wrong `type` |
| 401 | `unauthorized` | Key missing or wrong |
| 413 | `file_too_large` | More than 25 MB |
| 415 | `unsupported_file_type` | File extension not supported |
| 503 | `server_busy` | Send again after `Retry-After` seconds |
| 500 | `internal_error` | Unexpected server error, see the server log |

## 5. Without the server

```python
from form20_ocr.model import Form20Model     # with PYTHONPATH=src

model = Form20Model()                         # load once, use for every document
result = model.extract("form20.pdf", "form20")            # same JSON as the API
result = model.extract(["page1.jpg", "page2.jpg"])        # page photos of one form
```

## 6. What was tested

| Document | Tested on |
|---|---|
| Form 20 | 216 real forms, plus simulated scans and photos: 99.9% of values right on clean scans and phone photos, 92.5% on very poor photos |
| RC | One real Virtual RC image and made-up pictures. **Test on real cards before relying on it** |
| HSRP | Made-up pictures only. **Test on real papers before relying on it.** A plate photo does not prove that the plate is genuine |

Speed on an Intel i5-12400 with 4 threads: about 0.1 s for a digital PDF, about 2.3 s for a scan or photo.
