"""RC, HSRP, document validation and photo input, on drawn pictures with made-up data."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from form20_ocr.address import split_address
from form20_ocr.documents import registration_number
from form20_ocr.model import Form20Model

try:
    from tests.test_form20 import draw, make_form
except ImportError:
    from test_form20 import draw, make_form


def picture(items, size=(1100, 1000), back=(255, 255, 255), px=24):
    """``items``: (x, y, text) or (x, y, text, pixel height)."""
    im = Image.new("RGB", size, back)
    d = ImageDraw.Draw(im)
    for x, y, text, *h in items:
        d.text((x, y), text, fill=(15, 15, 15), font=ImageFont.load_default(h[0] if h else px))
    return np.asarray(im)[:, :, ::-1].copy()


def table(rows, x2=520, top=140, step=46):
    return [(x, top + i * step, t) for i, (a, b) in enumerate(rows) for x, t in ((60, a), (x2, b)) if t]


RC_ROWS = [("Regn. Number", "TN48AB1234"), ("Date of Regn.", "05-01-2026"), ("Regn. Validity", "04-01-2041"), ("Owner Name", "ASHA KUMARI R"),
           ("Son/Daughter/Wife of", "RAVI KUMAR"), ("Address", "12 LAKE STREET, SAMPLE NAGAR,"), ("", "Karur, Tamil Nadu, 639001"),
           ("Chassis Number", "MA1XX2XXXXX012345"), ("Engine Number", "K12TEST00001"), ("Maker's Name", "SAMPLE MOTORS LTD"),
           ("Model Name", "SAMPLE CAR LXI"), ("Vehicle Class", "Motor Car (LMV)"), ("Fuel", "PETROL"), ("Colour", "BLUE"),
           ("Registration Authority", "KARUR RTO")]
HSRP_ROWS = [("Order No.", "HX12345678"), ("Order Date", "10-01-2026"), ("Owner Name", "ASHA KUMARI R"), ("Vehicle Registration No.", "TN48AB1234"),
             ("Chassis No.", "MA1XX2XXXXX012345"), ("Engine No.", "K12TEST00001"), ("Front Laser Code", "AA123456789"), ("Rear Laser Code", "AA123456790"),
             ("Fuel Type", "PETROL")]


class SmallRules(unittest.TestCase):
    def test_city_state_pincode(self) -> None:
        for text, want in {
            "NO 2 EAST STREET, PALLAM, Karur Tamil Nadu 639205": ("Karur", "Tamil Nadu", "639205"),
            "FIRST CROSS, ARIYANKUPPAM, Puducherry Puducherry 605007": ("Puducherry", "Puducherry", "605007"),
            "5 HILL VIEW COIMBATORE ROAD, The Nilgiris Tamil Nadu 643001": ("The Nilgiris", "Tamil Nadu", "643001"),
            "SAMPLE HOUSE, NEAR CHURCH, Alappuzha-689123": ("Alappuzha", "Kerala", "689123"),
            "1 MG ROAD, Bengaluru Karnataka 560001": ("Bengaluru", "Karnataka", "560001"),
            "NO ADDRESS": (None, None, None),
        }.items():
            self.assertEqual(tuple(split_address(text).values()), want, text)

    def test_registration_numbers(self) -> None:
        for text, want in {"TN 48 AB 1234": "TN48AB1234", "KL01A4321": "KL01A4321", "IND TN-01-A-0001": "TN01A0001", "22 BH 1234 AA": "22BH1234AA",
                           "TNO1A0001": "TN01A0001", "BLUVO": None, "HELLO WORLD": None, "MA1XX2XXXXX012345": None}.items():
            self.assertEqual(registration_number(text), want, text)


class DocumentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = Form20Model(threads=3)
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.model.close()
        cls.tmp.cleanup()

    def read(self, *images, expect=None, ext=".png"):
        paths = []
        for i, im in enumerate(images):
            paths.append(Path(self.tmp.name) / f"p{i}{ext}")
            Image.fromarray(im[:, :, ::-1]).save(paths[-1])
        return self.model.extract(paths if len(paths) > 1 else paths[0], expect)

    @staticmethod
    def values(group):
        return {k: (f["value"] or "").replace(" ", "") for k, f in group.items()}

    def test_rc_card(self) -> None:
        out = self.read(picture([(330, 50, "CERTIFICATE OF REGISTRATION", 30), *table(RC_ROWS)]))
        self.assertEqual((out["ok"], out["document_type"]), (True, "rc"), out)
        got = self.values(out["rc_details"])
        for key, want in {"registration_number": "TN48AB1234", "name": "ASHAKUMARIR", "relation_name": "RAVIKUMAR", "city": "Karur",
                          "state": "TamilNadu", "pincode": "639001", "chassis_number": "MA1XX2XXXXX012345", "engine_number": "K12TEST00001",
                          "registration_valid_upto": "04-01-2041", "fuel_type": "PETROL", "registering_authority": "KARURRTO"}.items():
            self.assertEqual(got[key], want, key)
        self.assertTrue(out["validation"]["valid"], out["validation"])

    def test_hsrp_receipt_and_plate(self) -> None:
        out = self.read(picture([(230, 50, "HIGH SECURITY REGISTRATION PLATE - RECEIPT", 30), *table(HSRP_ROWS)]))
        self.assertEqual(out["document_type"], "hsrp", out)
        got = self.values(out["hsrp_details"])
        self.assertEqual((got["registration_number"], got["front_laser_code"], got["rear_laser_code"], got["order_number"]),
                         ("TN48AB1234", "AA123456789", "AA123456790", "HX12345678"))
        plate = self.read(picture([(150, 60, "TN 48 AB 1234", 110)], size=(1000, 260), back=(245, 245, 245)))
        self.assertEqual((plate["document_type"], plate["hsrp_details"]["registration_number"]["value"]), ("hsrp", "TN48AB1234"), plate)
        self.assertTrue(plate["notes"])  # says that a photo alone proves nothing

    def test_other_papers_are_refused(self) -> None:
        invoice = picture([(420, 50, "TAX INVOICE", 34), *table([("GSTIN", "33ABCDE1234F1Z5"), ("Regn. Number", "TN48AB1234"), ("Owner Name", "ASHA"),
                          ("Chassis No.", "MA1XX2XXXXX012345"), ("Engine No.", "K12TEST00001"), ("Model Name", "SAMPLE"), ("Colour", "BLUE"),
                          ("HSRP charges", "500.00"), ("Total", "559,899.00")])])
        for im in (invoice, picture([(300, 100, "CURRICULUM VITAE", 34), *table([("Name", "ASHA"), ("Address", "KARUR")])]), picture([])):
            out = self.read(im)
            self.assertEqual((out["ok"], out["error_code"]), (False, "unsupported_document"), out)
            self.assertNotIn("rc_details", out)

    def test_expected_type_is_enforced(self) -> None:
        rc = picture([(330, 50, "CERTIFICATE OF REGISTRATION", 30), *table(RC_ROWS)])
        out = self.read(rc, expect="form20")
        self.assertEqual((out["ok"], out["error_code"], out["document_type"]), (False, "wrong_document", "rc"))
        self.assertTrue(self.read(rc, expect="rc")["ok"])

    def test_separate_page_photos_make_one_form(self) -> None:
        pages = [draw(p) for p in make_form()]
        out = self.read(pages[1], pages[0], ext=".jpg")  # any order
        self.assertTrue(out["ok"], out)
        got = self.values(out["rc_details"])
        self.assertEqual((got["chassis_number"], got["fuel_type"]), ("MA1XX2XXXXX012345", "PETROL(E20)"))


if __name__ == "__main__":
    unittest.main()
