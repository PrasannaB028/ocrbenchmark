"""The HTTP API that front ends and back ends call: confidence, decision, error codes, keys and allowed web sites."""

from __future__ import annotations

import io
import json
import os
import unittest
from unittest import mock

from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from form20_ocr.model import Form20Model
from form20_ocr.openapi import ERRORS
from form20_ocr.server import build_app

try:
    from tests.test_form20 import draw, make_form
    from tests.test_vehicle_documents import RC_ROWS, picture, table
except ImportError:
    from test_form20 import draw, make_form
    from test_vehicle_documents import RC_ROWS, picture, table


def png(bgr) -> bytes:
    out = io.BytesIO()
    Image.fromarray(bgr[:, :, ::-1]).save(out, "PNG")
    return out.getvalue()


def rc_photo(rows=RC_ROWS) -> bytes:
    return png(picture([(330, 50, "CERTIFICATE OF REGISTRATION", 30), *table(rows)]))


class ApiTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = Form20Model(threads=3)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.model.close()

    async def client(self, max_mb: int = 25, **env: str) -> TestClient:
        with mock.patch.dict(os.environ, {"OCR_API_KEY": "", "FORM20_ALLOWED_ORIGINS": "", **env}):
            client = TestClient(TestServer(build_app(self.model, max_mb=max_mb)))
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return client

    async def send(self, client: TestClient, *files, query: str = "", **headers: str):
        form = FormData()
        for name, data in files:
            form.add_field("file", data, filename=name)
        r = await client.post("/v1/form20?save=0" + query, data=form, headers=headers)
        return r, await r.json()

    async def test_form20_pages_with_confidence(self) -> None:
        pages = [(f"p{i}.png", png(draw(p))) for i, p in enumerate(make_form())]
        r, out = await self.send(await self.client(), *pages, query="&type=form20")
        self.assertEqual((r.status, out["ok"], out["document_type"]), (200, True, "form20"), out)
        self.assertIn(out["decision"], ("accept", "check"))
        self.assertEqual(out["decision"] == "accept", out["quality"] == "complete")
        self.assertTrue(0 <= out["confidence"]["lowest_score"] <= out["confidence"]["score"] <= 1)
        for group in ("rc_details", "form20_fields"):
            for field in out[group].values():
                self.assertIsInstance(field["needs_check"], bool)

    async def test_missing_and_invalid_values_are_marked(self) -> None:
        client = await self.client()
        _, good = await self.send(client, ("rc.png", rc_photo()))
        self.assertEqual((good["decision"], good["validation"]["valid"]), ("accept", True), good["flags"])
        self.assertGreater(good["confidence"]["score"], 0.9)
        rows = [("Chassis Number", "MA1XX2XXXX") if a == "Chassis Number" else (a, b) for a, b in RC_ROWS if a != "Engine Number"]
        _, bad = await self.send(client, ("rc.png", rc_photo(rows)))
        self.assertEqual((bad["ok"], bad["decision"], bad["validation"]["valid"]), (True, "check", False), bad)
        self.assertTrue(bad["rc_details"]["chassis_number"]["needs_check"] and bad["rc_details"]["engine_number"]["needs_check"])
        self.assertFalse(bad["rc_details"]["pincode"]["needs_check"])
        self.assertEqual((bad["confidence"]["lowest_field"], bad["confidence"]["lowest_score"]), ("engine_number", 0.0))

    async def test_every_error_has_a_code(self) -> None:
        client = await self.client(max_mb=1)
        for files, query, want in (
            ([("rc.png", rc_photo())], "&type=form20", "wrong_document"),
            ([("cv.png", png(picture([(300, 100, "CURRICULUM VITAE", 34)])))], "", "unsupported_document"),
            ([("broken.pdf", b"not a pdf")], "", "unreadable_file"), ([("broken.jpg", b"not a photo")], "", "unreadable_file"),
            ([("a.docx", b"x")], "", "unsupported_file_type"), ([("a.png", b"x")], "&type=pan", "bad_request"),
            ([("a.png", b"")], "", "bad_request"), ([("a.png", b"x")] * 13, "", "bad_request"),
            ([("big.png", b"0" * (1024 * 1024 + 1))], "", "file_too_large"),
        ):
            r, out = await self.send(client, *files, query=query)
            self.assertEqual((r.status, out["ok"], out["error_code"], out["decision"]), (ERRORS[want][0], False, want, "reject"), out)
            self.assertTrue(out["error"])
        for kind, body in (("application/json", b"{}"), ("multipart/form-data", b"x")):
            r = await client.post("/v1/form20", data=body, headers={"Content-Type": kind})
            self.assertEqual((r.status, (await r.json())["error_code"]), (400, "bad_request"))

    async def test_key_and_allowed_web_sites(self) -> None:
        client = await self.client(OCR_API_KEY="secret", FORM20_ALLOWED_ORIGINS="http://localhost:3000")
        r, out = await self.send(client, ("a.png", b"x"), Origin="http://localhost:3000")
        self.assertEqual((r.status, out["error_code"], r.headers["Access-Control-Allow-Origin"]), (401, "unauthorized", "http://localhost:3000"))
        ask = {"Access-Control-Request-Method": "POST"}
        r = await client.options("/v1/form20", headers={"Origin": "http://localhost:3000", **ask})
        self.assertEqual((r.status, r.headers["Access-Control-Allow-Origin"]), (204, "http://localhost:3000"))
        r = await client.options("/v1/form20", headers={"Origin": "http://evil.example", **ask})
        self.assertNotIn("Access-Control-Allow-Origin", r.headers)

    async def test_openapi_describes_the_real_result(self) -> None:
        client = await self.client()
        spec = await (await client.get("/openapi.json")).json()
        _, out = await self.send(client, ("rc.png", rc_photo()))
        result = spec["components"]["schemas"]["Result"]["properties"]
        self.assertLessEqual(set(out["rc_details"]), set(result["rc_details"]["properties"]))
        self.assertLessEqual({"decision", "confidence", "validation", "form20_fields", "hsrp_details"}, set(result))
        json.dumps(spec)


if __name__ == "__main__":
    unittest.main()
