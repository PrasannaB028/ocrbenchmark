# Notes for coding agents

Two separate readers live in this repository. Do not change one while working on the other.

| | Invoice OCR | Form 20 / RC / HSRP reader |
|---|---|---|
| Code | `src/invoice_ocr` | `src/form20_ocr` |
| Models | `models/` | `models/form20` |
| Start | `python -m invoice_ocr serve` (port 8000) | `python -m form20_ocr serve` (port 8020) |
| Guide | `README.md` | `docs/FORM20_API.md` |

`form20_ocr` uses `pdf_native`, `schemas` and `validators` of `invoice_ocr`, nothing else.

**To call the Form 20 API** read `docs/FORM20_API.md` or `GET /openapi.json`. Branch on `ok`, `decision`, `error_code` and `needs_check`, not on message texts.

**To change the Form 20 reader** (all in `src/form20_ocr`):

- `model.py` whole document; `engine.py` text reading; `layout.py` rows of a scanned page; `form.py` Form 20 fields; `documents.py` RC and HSRP
- `validate.py` checks; `confidence.py` score, decision, `needs_check`; `server.py` and `openapi.py` the API; `lexicon.json` known names
- A new error code goes in `ERRORS` in `openapi.py` and in the guide.

Tests: `python -m unittest discover -s tests` with `PYTHONPATH=src`. The Form 20 tests alone: `-p "test_form20*.py"` and `-p "test_vehicle*.py"`.

**Privacy:** forms and results hold personal data. Never commit real documents, anything in `results/`, or real names and numbers in tests.
