"""Fast (no-model) tests for the production server's routing, back-pressure and result shape."""

from __future__ import annotations

import unittest

from invoice_ocr.adapters.hybrid_adapter import native_route_accepts
from invoice_ocr.schemas import OCRToken, PagePrediction
from invoice_ocr.server import FIELD_LABELS, ExtractionEngine, build_result, default_layout


def _page(status: str, chars: int = 0, coverage: float = 0.0, idx: int = 0) -> PagePrediction:
    return PagePrediction(
        doc_id="d",
        page_index=idx,
        status=status,
        route_used="x->native_pdf",
        backend_info={"native_check": {"char_count": chars, "image_coverage": coverage}},
    )


class NativeRouteTests(unittest.TestCase):
    def test_all_native_pages_accepted(self) -> None:
        self.assertTrue(native_route_accepts([_page("ok", 500), _page("ok", 300, idx=1)]))

    def test_scanned_pdf_goes_to_ocr(self) -> None:
        self.assertFalse(native_route_accepts([_page("not_applicable", 0, 0.9)]))

    def test_trailing_signature_page_accepted(self) -> None:
        self.assertTrue(native_route_accepts([_page("ok", 900), _page("not_applicable", 40, 0.05, idx=1)]))

    def test_trailing_full_scan_page_rejected(self) -> None:
        self.assertFalse(native_route_accepts([_page("ok", 900), _page("not_applicable", 40, 0.9, idx=1)]))

    def test_empty_rejected(self) -> None:
        self.assertFalse(native_route_accepts([]))


class ResultShapeTests(unittest.TestCase):
    def test_build_result_has_all_fields(self) -> None:
        tok = OCRToken(text="PAN: ABCDE1234F", confidence=0.99, bbox_xyxy=[0, 0, 100, 10], poly=[[0, 0]])
        page = PagePrediction(doc_id="d", page_index=0, status="ok", route_used="hybrid_intel_fast->native_pdf",
                              raw_text="PAN: ABCDE1234F", tokens=[tok])
        res = build_result([page], route_default="native_pdf", pipeline_s=0.01)
        self.assertEqual(set(res["fields"]), set(FIELD_LABELS))
        self.assertEqual(res["route"], "native_pdf")
        self.assertIn(res["quality"], {"complete", "partial", "review_needed"})
        self.assertEqual(res["fields"]["pan_number"]["value"], "ABCDE1234F")
        self.assertTrue(res["fields"]["pan_number"]["format_valid"])
        self.assertIn("raw_text", res["pages"][0])
        self.assertIn("line_items", res)


class BackPressureTests(unittest.TestCase):
    def test_rejects_beyond_max_pending(self) -> None:
        eng = ExtractionEngine(workers=1, threads_per_worker=1, max_pending=2)
        try:
            self.assertTrue(eng.try_acquire())
            self.assertTrue(eng.try_acquire())
            self.assertFalse(eng.try_acquire())
            self.assertEqual(eng.stats["rejected_busy"], 1)
            eng.release()
            self.assertTrue(eng.try_acquire())
        finally:
            eng._fast.shutdown(wait=False)

    def test_default_layout(self) -> None:
        self.assertEqual(default_layout(12, 32.0), (12, 1))
        self.assertEqual(default_layout(8, 4.0), (2, 1))   # RAM-capped
        self.assertEqual(default_layout(2, 1.0), (1, 1))


class ApiKeyTests(unittest.IsolatedAsyncioTestCase):
    async def test_api_key_required_when_configured(self) -> None:
        import os

        from aiohttp.test_utils import TestClient, TestServer

        from invoice_ocr.server import build_app

        os.environ["OCR_API_KEY"] = "secret-123"
        eng = ExtractionEngine(workers=1, threads_per_worker=1)
        try:
            client = TestClient(TestServer(build_app(eng)))
            await client.start_server()
            try:
                self.assertEqual((await client.get("/health")).status, 200)
                self.assertEqual((await client.post("/v1/extract")).status, 401)
                r = await client.post("/v1/extract", headers={"X-API-Key": "secret-123"})
                self.assertEqual(r.status, 400)  # authorised, but no multipart body
            finally:
                await client.close()
        finally:
            os.environ.pop("OCR_API_KEY", None)


if __name__ == "__main__":
    unittest.main()
