"""Form 20 extraction on a synthetic page layout (all names and numbers are made up)."""

from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from form20_ocr.correct import correct, find_bank, snap
from form20_ocr.engine import keep_spaces
from form20_ocr.export import to_csv
from form20_ocr.form import _read_headers, extract_form20, is_form20, parse_insurance, vote_chassis
from form20_ocr.model import Form20Model
from invoice_ocr.schemas import OCRToken, PagePrediction

LINE = 22
# (number, label lines, value lines)
PAGE1 = [
    ("1.", ["Full Name of the Person to be registered as registered", "owner"], ["ASHA KUMARI R"]),
    ("", ["Son/Wife/Daughter of"], ["W/O: TEST PERSON"]),
    ("2.", ["Age of the Person to be registered as registered owner"], []),
    ("3.", ["Permanent address (Electoral Roll / Life", "Insurance Policy / Passport", "any office", "enclosed)"],
     ["12 SAMPLE STREET", "Sampletown Tamil Nadu", "600001"]),
    ("4.", ["Temporary address/Official address, if any"], ["12 SAMPLE STREET", "Sampletown Tamil Nadu 600001"]),
    ("4A.", ["Ownership Type"], ["INDIVIDUAL"]),
    ("5.", ["Duration of stay at the present address"], []),
    ("6.", ["PAN Number (Optional)"], []),
    ("12.", ["Class of Vehicle (If motor cycle, whether with or without", "gear)"], ["Motor Car"]),
    ("14.", ["Type of Body"], ["HATCHBACK"]),
    ("16.", ["Makers Name"], ["SAMPLE MOTORS LTD"]),
    ("21.", ["Maker’s classification or if not known, wheel base"], ["SAMPLE ZX 1.2"]),
    ("22.", ["Chassis No(Affix Pencil print)"], ["MA1XX2XXXXX012345"]),
    ("23.", ["Engine Number or Motor Number in case of Battery", "Operated Vehicles"], ["K12TEST00001"]),
    ("24.", ["Seating Cap(Including Driver)"], ["5"]),
]
PAGE2 = [
    ("25.", ["Fuel used in the engine"], ["PETROL(E20)"]),
    ("26.", ["Unladen weight(kgs)"], ["975"]),
    ("28.", ["Colour or colours of body wings and front", "end"], ["BLUE"]),
    ("34.", ["Type of body"], []),
    ("35.", ["Unladen weight"], []),
    ("39.", ["Gross Vehicle Weight(kgs)"], ["1410"]),
    ("40.", ["The vehicle is covered by a valid certificate", "of Insurance under Chapter XI of the Act"],
     ["SAMPLE ASSURANCE CO. LTD.. Covernote", "No.-12345678901234567890, Valid From 19-Dec-2026 To 18-", "Dec-2029"]),
    ("41.", ["The vehicle is exempted from Insurance."], []),
]


def tok(x: float, y: float, text: str) -> OCRToken:
    return OCRToken(text=text, confidence=1.0, bbox_xyxy=[x, y, x + 8 * len(text), y + LINE], poly=[])


def make_page(idx, rows, colon_x, value_x, extra=(), chassis="MA1XX2XXXXX012345", skip=()):
    toks = [tok(100, 20, "Owner: ASHA KUMARI R"), tok(459, 20, "Mobile: 9000000001"), tok(818, 20, f"Chassis: {chassis}")]
    toks += [tok(*e) for e in extra]
    y = 230 if idx == 0 else 60
    for number, label, value in rows:
        height = max(len(label), len(value), 1)
        if number:
            toks.append(tok(100, y, number))
        toks.append(tok(colon_x, y, ":"))
        for lines, x in ((label, 163), (value, value_x)):
            top = y + (height - len(lines)) * LINE / 2  # shorter cell is vertically centred
            toks += [tok(x, top + i * LINE, s) for i, s in enumerate(lines) if s not in skip]
        y += height * LINE
    return PagePrediction(doc_id="d", page_index=idx, status="ok", route_used="native_pdf", tokens=toks,
                          raw_text="\n".join(t.text for t in toks), image_width=1275, image_height=1650)


HEAD = [(551, 60, "FORM 20"), (208, 95, "APPLICATION FOR REGISTRATION OF A MOTOR VEHICLE"),
        (100, 137, "The REGISTERING AUTHORITY"), (100, 159, "SAMPLETOWN RTO")]


def make_form(**kw):
    p3 = make_page(2, [], 664, 727, extra=[
        (100, 165, "Hypothecation Details: (1) Hypothecation Type :HT, Financier's Name :SAMPLE FINANCE LIMITED"),
        (100, 186, "Strike out whatever is inapplicable."),
        (100, 400, "The above said motor vehicle has been assigned the Registration number NEW . and registered")])
    return [make_page(0, PAGE1, 664, 727, extra=HEAD, **kw), make_page(1, PAGE2, 564, 626), p3]


class Form20Tests(unittest.TestCase):
    def rc(self, pages):
        return {k: f["value"] for k, f in extract_form20(pages)["rc_details"].items()}

    def test_rc_details(self) -> None:
        self.assertTrue(is_form20(make_form()))
        self.assertEqual({k: v for k, v in self.rc(make_form()).items() if v}, {
            "name": "ASHA KUMARI R", "relation_name": "TEST PERSON",
            "address": "12 SAMPLE STREET Sampletown Tamil Nadu 600001", "city": "Sampletown",
            "state": "Tamil Nadu", "pincode": "600001", "chassis_number": "MA1XX2XXXXX012345",
            "engine_number": "K12TEST00001", "maker_name": "SAMPLE MOTORS LTD", "model_name": "SAMPLE ZX 1.2",
            "vehicle_class": "Motor Car", "fuel_type": "PETROL(E20)", "color": "BLUE", "gvw": "1410",
            "seat_capacity": "5", "financier": "SAMPLE FINANCE LIMITED", "insurance_company": "SAMPLE ASSURANCE CO. LTD.",
            "insurance_policy_number": "12345678901234567890", "insurance_valid_upto": "18-12-2029",
            "registering_authority": "SAMPLETOWN RTO"})

    def test_blank_items_stay_blank(self) -> None:
        out = extract_form20(make_form())
        for key in ("age", "duration_of_stay", "pan_number", "trailer_body_type", "trailer_unladen_weight", "insurance_exempted"):
            self.assertIsNone(out["form20_fields"][key]["value"], key)
        self.assertEqual(out["rc_details"]["registration_number"]["status"], "not_in_form20")
        self.assertEqual((out["quality"], out["flags"]), ("complete", []))

    def test_unreadable_label_does_not_shift_neighbours(self) -> None:
        out = extract_form20(make_form(skip=("Type of Body",)))
        self.assertIsNone(out["form20_fields"]["body_type"]["value"])
        self.assertEqual(out["form20_fields"]["vehicle_class"]["value"], "Motor Car")
        self.assertEqual(out["form20_fields"]["maker_name"]["value"], "SAMPLE MOTORS LTD")
        self.assertIsNone(out["form20_fields"]["trailer_body_type"]["value"])

    def test_missing_engine_or_mixed_vehicles_need_review(self) -> None:
        out = extract_form20(make_form(skip=("K12TEST00001",)))
        self.assertEqual((out["quality"], out["missing_core_fields"]), ("review_needed", ["engine_number"]))
        out = extract_form20(make_form(chassis="MA1XX2XXXXX099999"))
        self.assertEqual(out["quality"], "review_needed")
        self.assertIn("chassis_number_differs_between_pages", out["flags"])

    def test_insurance_without_period(self) -> None:
        got = parse_insurance("SAMPLE GENERAL Policy No. AB/000123")
        self.assertEqual((got["company"], got["number"], got["valid_upto"]), ("SAMPLE GENERAL", "AB/000123", None))

    def test_sale_certificate_is_not_form20(self) -> None:
        rows = [("1.", ["Class of vehicle"], ["Motor Car"]), ("2.", ["Makers Name"], ["X"]), ("3.", ["Chassis No"], ["Y"]),
                ("4.", ["Horse power or cubic capacity"], ["81"]), ("5.", ["Month and year of manufacture"], ["Nov-2026"]),
                ("6.", ["Type of body"], ["SUV"]), ("7.", ["Unladen weight"], ["900"])]
        self.assertFalse(is_form20([make_page(0, rows, 664, 727, extra=[(551, 60, "FORM 21"), (208, 95, "SALE CERTIFICATE")])]))
        self.assertFalse(is_form20([]))


class CorrectionTests(unittest.TestCase):
    def test_chassis_vote(self) -> None:
        good = "MA1XX2XXXXX012345"
        v, flags = vote_chassis(("MA1XX2XXXXXO12345", 0.9, 0), [("MA1XX2XXXXX012845", 0.6, 1), (good, 0.9, 2)])
        self.assertEqual((v[0], flags), (good, []))
        _, flags = vote_chassis((good, 1.0, 0), [("MZB99PPLKJH777777", 1.0, 1)])
        self.assertEqual(flags, ["chassis_number_differs_between_pages"])

    def test_field_repairs(self) -> None:
        self.assertEqual(correct("pan_number", "A8CDE12E4F"), "ABCDE12E4F")  # only look-alikes are changed
        self.assertEqual(correct("pan_number", "ABCDE1Z34F"), "ABCDE1234F")
        self.assertEqual(correct("manufacture_month", "Nav=2026"), "Nov-2026")
        self.assertEqual(correct("cubic_capacity", "1197,00"), "1197.00")

    def test_snap_never_changes_digits(self) -> None:
        self.assertEqual(snap("model_name", "BALENODELTA 2520"), "BALENO DELTA 2520")
        self.assertEqual(snap("model_name", "BALENO DELTA 2521"), "BALENO DELTA 2521")

    def test_unclear_bank_is_not_guessed(self) -> None:
        self.assertEqual(find_bank("Name INDIAN OVERSEAS BANK Strike"), "INDIAN OVERSEAS BANK")
        self.assertIsNone(find_bank("NPARAM FINANCE LIMITED"))

    def test_csv_keeps_long_numbers(self) -> None:
        text = to_csv([{**extract_form20(make_form()), "file_name": "a.pdf"}, {"file_name": "b.pdf", "error": "broken"}])
        self.assertIn('=""12345678901234567890""', text)
        self.assertEqual(len(text.strip().splitlines()), 3)


def draw(page: PagePrediction, deg: float = 0.0) -> np.ndarray:
    im = np.full((1650, 1275, 3), 255, np.uint8)
    for t in page.tokens:
        x, y = int(t.bbox_xyxy[0]), int(t.bbox_xyxy[3] - 5)
        text = t.text.replace("\u2019", "'")
        size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0][0]
        room = 480 if x == 163 else 540
        cv2.putText(im, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52 * min(1, room / size), (20, 20, 20), 1, cv2.LINE_AA)
    m = cv2.getRotationMatrix2D((637, 825), deg, 1)
    return cv2.warpAffine(im, m, (1275, 1650), borderValue=(255, 255, 255))


class ScanTests(unittest.TestCase):
    """End to end on drawn pages, through detection, reading and matching."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model = Form20Model(threads=2)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.model.close()

    def test_scan_with_tilt_photo_and_upside_down_page(self) -> None:
        import tempfile
        from pathlib import Path

        from PIL import Image

        p1, p2 = (draw(p, 1.2) for p in make_form()[:2])
        p1[440:640, 250:640] = (180, 90, 30)  # a photo stuck over the labels of rows 3 to 6
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "form.tif"
            pages = [Image.fromarray(np.ascontiguousarray(p[:, :, ::-1])) for p in (p1, np.rot90(p2, 2))]
            pages[0].save(path, save_all=True, append_images=pages[1:])
            out = self.model.extract(path)
        self.assertTrue(out["ok"], out)
        got = {k: (f["value"] or "").replace(" ", "") for k, f in out["rc_details"].items()}
        for key, want in {"name": "ASHAKUMARIR", "chassis_number": "MA1XX2XXXXX012345", "engine_number": "K12TEST00001",
                          "fuel_type": "PETROL(E20)", "gvw": "1410", "seat_capacity": "5",
                          "insurance_valid_upto": "18-12-2029", "vehicle_class": "MotorCar"}.items():
            self.assertEqual(got[key], want, key)
        self.assertTrue(out["notes"])  # page 3 missing is said, not hidden

    def test_bad_files_do_not_raise(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            for name in ("a.pdf", "a.jpg", "a.txt"):
                p = Path(tmp) / name
                p.write_bytes(b"not a real file")
                self.assertFalse(self.model.extract(p)["ok"])
            blank = Path(tmp) / "b.png"
            cv2.imwrite(str(blank), np.full((900, 700, 3), 255, np.uint8))
            self.assertFalse(self.model.extract(blank)["ok"])


class GoodsVehicleTests(unittest.TestCase):
    """Tyre and axle values are printed as one piece (": 155 R13 LT 8PR") in their own column."""

    def test_digital_colon_glued_to_value(self) -> None:
        def axles(number, title, front="", rear=""):
            return [(number, [title], []), ("", ["a) Front axle"], [front] if front else []), ("", ["b) Rear axle"], [rear] if rear else []),
                    ("", ["c) Any Other axle"], []), ("", ["d) Tandem axle"], [])]

        rows = [*PAGE2[:3], *axles("30.", "Number Description size and ply rating of tyres", "155 R13 LT 8PR", "165 R14 8PR"),
                *axles("32.", "Maximum axle weight in (Kg.)"), *PAGE2[3:5], *axles("36.", "Number, description and size of tyres"),
                *axles("37.", "Maximum axle weight in (Kg.)"), *PAGE2[5:]]
        pages = make_form()
        pages[1] = make_page(1, rows, 564, 626)
        for text in ("155 R13 LT 8PR", "165 R14 8PR"):
            value = next(t for t in pages[1].tokens if t.text == text)
            colon = next(t for t in pages[1].tokens if t.text == ":" and t.bbox_xyxy[1] == value.bbox_xyxy[1])
            pages[1].tokens.remove(colon)
            value.text, value.bbox_xyxy[0], value.bbox_xyxy[2] = ": " + text, 417, 417 + 8 * len(text)
        out = extract_form20(pages)["form20_fields"]
        self.assertEqual([out[k]["value"] for k in ("tyres_front", "tyres_rear", "tyres_other")], ["155 R13 LT 8PR", "165 R14 8PR", None])

    def test_scan_values_follow_their_heading(self) -> None:
        from form20_ocr.engine import Box
        from form20_ocr.layout import Line
        from form20_ocr.model import _axle_values

        def line(text: str, x: float, row: int) -> Line:
            y = 20.0 * row
            return Line(Box(np.array([[x, y], [x + 90, y], [x + 90, y + 18], [x, y + 18]], np.float32), text, 0.95), x, y, 20.0)

        labels = [line(t, 100, i) for i, t in enumerate(["Number Description size and ply rating of tyres", "a) Front axle", "b) Rear axle",
                  "Maximum axlo wnight in (Kg.3", "a) Front axle", "b) Rear axle"])]
        values = [line(": 155 R13C 8PR", 330, 1), line(": 700", 330, 4), line(": 950", 330, 5)]
        got = {k: v.text for k, v in _axle_values(labels, values, 20.0).items()}
        self.assertEqual(got, {"tyres_front": ": 155 R13C 8PR", "max_axle_weight_front": ": 700", "max_axle_weight_rear": ": 950"})


class RepairTests(unittest.TestCase):
    def test_address_and_insurance(self) -> None:
        self.assertEqual(correct("permanent_address", "1 Tami STREET KEELA, Tirunelvell Tami Nadu 627414"),
                         "1 Tami STREET KEELA, Tirunelveli Tamil Nadu 627414")
        self.assertEqual(correct("temporary_address", "NO 2, Puducherry Puducherry 605007"), "NO 2, Puducherry Puducherry 605007")
        got = correct("insurance", "THE NEW INDIA ASSURANCE CO. LTD.. CoVemote No.-9800, Vald From 26-Deo-2026 To 25. Dec-2029")
        self.assertEqual(got, "THE NEW INDIA ASSURANCE CO. LTD.. Covernote No.-9800, Valid From 26-Dec-2026 To 25-Dec-2029")
        self.assertEqual(correct("body_type", "5 DOOR STEEL SHELL"), "5 DOOR STEEL SHELL")

    def test_key_value_export(self) -> None:
        from form20_ocr.export import key_values, to_key_value_csv

        res = {**extract_form20(make_form()), "file_name": "a.pdf"}
        self.assertEqual(key_values([res])["a.pdf"]["RC details"]["Name"], res["rc_details"]["name"]["value"])
        lines = to_key_value_csv([res]).strip().splitlines()
        self.assertEqual(len(lines), 1 + len(res["rc_details"]) + len(res["form20_fields"]))


class BatchTests(unittest.TestCase):
    def test_folder_from_command_line(self) -> None:
        """Started as a user would: worker processes must come up, and one bad file must not stop the rest."""
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            cv2.imwrite(str(Path(tmp) / "a.png"), draw(make_form()[0]))
            (Path(tmp) / "bad.pdf").write_bytes(b"not a pdf")
            r = subprocess.run([sys.executable, "-m", "form20_ocr", "batch", tmp, "--out", tmp + "/out", "--workers", "2"],
                               capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            got = {d["file_name"]: d["ok"] for d in json.loads((Path(tmp) / "out/form20.json").read_text("utf-8"))}
        self.assertEqual(got, {"a.png": True, "bad.pdf": False})


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_upload_rules(self) -> None:
        import os
        from unittest import mock

        from aiohttp import FormData
        from aiohttp.test_utils import TestClient, TestServer

        from form20_ocr.server import build_app

        class Fake:
            def extract(self, path, expect=None):
                return {"ok": True, "quality": "complete", "flags": []}

        with mock.patch.dict(os.environ, {"OCR_API_KEY": "k"}):
            async with TestClient(TestServer(build_app(Fake()))) as c:
                self.assertEqual((await c.get("/health")).status, 200)
                self.assertEqual((await c.post("/v1/form20")).status, 401)
                for name, status in (("a.pdf", 200), ("a.exe", 415)):
                    body = FormData()
                    body.add_field("file", b"x", filename=name)
                    r = await c.post("/v1/form20?save=0", data=body, headers={"X-API-Key": "k"})
                    self.assertEqual(r.status, status)


class SecondReading(unittest.TestCase):
    def test_spaces_of_the_first_reading_are_kept(self):
        self.assertEqual(keep_spaces("ASHADEVIKUMAR", "ASHA DEVI KUMAR"), "ASHA DEVI KUMAR")
        self.assertEqual(keep_spaces("ASHA DEVIKUMAR", "ASHADEVI KUMAP"), "ASHA DEVI KUMAR")
        self.assertEqual(keep_spaces("PU M/S TEST", "PUU SM/S TEST"), "PU M/S TEST")
        self.assertEqual(keep_spaces("AB12CD", "AB 12 CD"), "AB12CD")

    def test_page_top_line_is_read_without_its_colons(self):
        for line in ("Owner: ASHA DEVI Mobile: 9876543210", "Owner ASHA DEVI Mobile 9876543210"):
            page = PagePrediction(doc_id="d", page_index=0, status="ok", route_used="ocr", image_width=1000, image_height=1400,
                                  tokens=[OCRToken(text=line, confidence=0.9, bbox_xyxy=[50, 40, 700, 60],
                                                    poly=[[50, 40], [700, 40], [700, 60], [50, 60]])])
            found = _read_headers([page])
            self.assertEqual((found["owner"][0][0], found["mobile"][0][0]), ("ASHA DEVI", "9876543210"))


if __name__ == "__main__":
    unittest.main()
