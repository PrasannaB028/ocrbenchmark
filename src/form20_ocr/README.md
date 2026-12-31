# Form 20 / RC / HSRP model

Reads Form 20, RC and HSRP papers (PDF or image) and returns their details. Any other document is refused. CPU only, offline.
It is separate from the invoice OCR: own models (`models/form20`), own web page, own port.
(It reuses the invoice package's PDF text reader, so keep both packages.)

**Developers and agents: the API guide is [docs/FORM20_API.md](../../docs/FORM20_API.md).**

## Use

    pip install -r requirements-form20.txt                          # once (Python 3.11)
    powershell -File scripts\run_form20.ps1                         # web page: http://localhost:8020/
    powershell -File scripts\run_form20.ps1 -Folder "C:\forms"      # whole folder -> results\form20\batch\form20.csv
    powershell -File scripts\run_form20.ps1 -Folder "C:\forms" -Benchmark   # results\form20\benchmark\report.html

A folder run writes `form20.csv` (one row per form), `key_values.csv` (one row per value) and `key_values.json`.
The benchmark adds `report.html`. All of these contain customer data: keep them on this computer.

API: `POST /v1/form20`, multipart field `file`. Add `?save=0` to not keep the result on disk.
If `OCR_API_KEY` is set, send it as the `X-API-Key` header.

Python: `Form20Model().extract("form.pdf")` from `form20_ocr.model`.

## Files

PDF, PNG, JPG/JPEG/JFIF, WEBP, HEIC (iPhone), BMP, TIFF (many pages), GIF.
Page photos of one form: tick "pages of one document" on the web page, or send several `file` fields in one API call.
The folder command reads each file as its own document.

## Accepted documents

`document_type` is `form20`, `rc` or `hsrp`. Add `?type=form20` (or `rc`, `hsrp`) to accept only that one.
Refused files return HTTP 422 with `ok: false`, `error` and `error_code`: `unsupported_document`, `wrong_document`,
`incomplete_form20`, `empty_form20` or `unreadable_file`.
RC and HSRP reading was tested on one real Virtual RC and on made-up pictures only. Test it on real papers before relying on it.

## Result

- `decision`: `accept`, `check` or `reject`; `confidence`: score of the document; `needs_check` on every field.
- `validation`: `valid`, and `errors` with a message per failed check (missing values, chassis, PAN, registration number, pincode
  against state, insurance dates).
- City / district, state and pincode are separate fields, for the RC address and for both Form 20 addresses.
- `hsrp_details` (HSRP) or `rc_details` (RC and Form 20).
- `rc_details`, `form20_fields`: each has `value`, `status` and `confidence`.
- `quality`: `complete`, `partial` (check the fields in `flags`), `review_needed` or `error`.
- `flags`: `not_read_X` (should be filled but could not be read), `low_confidence_X`, `check_X`.
- `pageN_hard_to_read`: several rows of that page could not be read; take a clearer photo.
- RC items that Form 20 does not have are marked `not_in_form20`.

`lexicon.json` lists known makers, models, colours, banks, insurers and dealers. Add new names there to improve scans.

## Models

PP-OCRv6 on ONNX Runtime: tiny (finds text, reads labels), small (reads values), medium (reads doubtful values again).
