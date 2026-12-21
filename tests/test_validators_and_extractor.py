"""Tests for GSTIN mod-36 checksum, Decimal math validation, and spatial extractor."""

from __future__ import annotations

import unittest

from invoice_ocr.automotive_extractor import split_customer_name
from invoice_ocr.extractor import extract_invoice_fields, normalize_date_str, parse_decimal_token
from invoice_ocr.schemas import OCRToken, PagePrediction
from invoice_ocr.validators import (
    compute_gstin_check_digit,
    detect_duplicate_invoices,
    validate_chassis_vin,
    validate_gstin,
    validate_invoice_extraction,
    validate_mobile,
    validate_pan,
    validate_pincode,
)


class TestValidatorsAndExtractor(unittest.TestCase):
    def test_gstin_checksum_valid_and_corrupted(self) -> None:
        prefix = "29AABCA1234F1Z"
        chk = compute_gstin_check_digit(prefix)
        valid_gstin = prefix + chk
        res_ok = validate_gstin(valid_gstin)
        self.assertTrue(res_ok["pattern_valid"])
        self.assertTrue(res_ok["checksum_valid"])

        wrong_chk = "0" if chk != "0" else "1"
        res_bad = validate_gstin(prefix + wrong_chk)
        self.assertTrue(res_bad["pattern_valid"])
        self.assertFalse(res_bad["checksum_valid"])

    def test_date_and_decimal_normalization(self) -> None:
        self.assertEqual(normalize_date_str("15-12-2026"), "2026-12-15")
        self.assertEqual(normalize_date_str("16/12/2026"), "2026-12-16")
        self.assertEqual(normalize_date_str("16 Dec 2026"), "2026-12-16")
        self.assertEqual(parse_decimal_token("Rs. 1,25,000.50"), "125000.50")
        self.assertEqual(parse_decimal_token("1180.00"), "1180.00")
        self.assertEqual(parse_decimal_token("INR 6000.00"), "6000.00")
        self.assertIsNone(parse_decimal_token("not-a-number"))

    def test_extractor_preserves_leading_zeros_and_validates_math(self) -> None:
        sup_gstin = "29AABCA1234F1Z" + compute_gstin_check_digit("29AABCA1234F1Z")
        tokens = [
            OCRToken("APEX COMPONENTS PVT LTD", 0.99, [40, 20, 320, 40], [[40, 20], [320, 20], [320, 40], [40, 40]]),
            OCRToken(f"Supplier GSTIN: {sup_gstin}", 0.98, [40, 50, 320, 70], [[40, 50], [320, 50], [320, 70], [40, 70]]),
            OCRToken("Invoice No: INV-0042", 0.99, [400, 50, 580, 70], [[400, 50], [580, 50], [580, 70], [400, 70]]),
            OCRToken("Invoice Date: 15-12-2026", 0.99, [400, 80, 580, 100], [[400, 80], [580, 80], [580, 100], [400, 100]]),
            OCRToken("PO No: PO-00981", 0.97, [400, 110, 580, 130], [[400, 110], [580, 110], [580, 130], [400, 130]]),
            # Table header
            OCRToken("HSN", 0.99, [40, 170, 90, 190], [[40, 170], [90, 170], [90, 190], [40, 190]]),
            OCRToken("Description", 0.99, [110, 170, 260, 190], [[110, 170], [260, 170], [260, 190], [110, 190]]),
            OCRToken("Qty", 0.99, [290, 170, 330, 190], [[290, 170], [330, 170], [330, 190], [290, 190]]),
            OCRToken("Rate", 0.99, [360, 170, 420, 190], [[360, 170], [420, 170], [420, 190], [360, 190]]),
            OCRToken("Taxable", 0.99, [450, 170, 530, 190], [[450, 170], [530, 170], [530, 190], [450, 190]]),
            # Row 1
            OCRToken("8504", 0.99, [40, 200, 90, 220], [[40, 200], [90, 200], [90, 220], [40, 220]]),
            OCRToken("Power Supply", 0.98, [110, 200, 250, 220], [[110, 200], [250, 200], [250, 220], [110, 220]]),
            OCRToken("2", 0.99, [295, 200, 320, 220], [[295, 200], [320, 200], [320, 220], [295, 220]]),
            OCRToken("500.00", 0.99, [365, 200, 420, 220], [[365, 200], [420, 200], [420, 220], [365, 220]]),
            OCRToken("1000.00", 0.99, [455, 200, 530, 220], [[455, 200], [530, 200], [530, 220], [455, 220]]),
            # Totals
            OCRToken("Taxable Amount: 1000.00", 0.99, [340, 260, 530, 280], [[340, 260], [530, 260], [530, 280], [340, 280]]),
            OCRToken("CGST @ 9%: 90.00", 0.99, [340, 285, 530, 305], [[340, 285], [530, 285], [530, 305], [340, 305]]),
            OCRToken("SGST @ 9%: 90.00", 0.99, [340, 310, 530, 330], [[340, 310], [530, 310], [530, 330], [340, 330]]),
            OCRToken("Grand Total: 1180.00", 0.99, [340, 340, 530, 360], [[340, 340], [530, 340], [530, 360], [340, 360]]),
        ]
        page = PagePrediction(doc_id="doc1", page_index=0, status="ok", route_used="test", tokens=tokens)
        ext = extract_invoice_fields([page])
        fields = ext["fields"]
        self.assertEqual(fields["invoice_number"], "INV-0042")
        self.assertEqual(fields["po_number"], "PO-00981")
        self.assertEqual(fields["invoice_date"], "2026-12-15")
        self.assertEqual(fields["invoice_date_raw"], "15-12-2026")
        self.assertEqual(fields["gross_total"], "1180.00")
        self.assertEqual(len(ext["line_items"]), 1)
        val = validate_invoice_extraction(fields, ext["line_items"])
        self.assertTrue(val["arithmetic_valid"], f"Unexpected flags: {val['flags']}")

        dups = detect_duplicate_invoices([("d1", fields), ("d2", dict(fields))])
        self.assertEqual(dups["d1"], ["d2"])

    def test_multipage_line_isolation_and_supplier_gstin_exclusion(self) -> None:
        p0 = PagePrediction(
            doc_id="mp1",
            page_index=0,
            status="ok",
            route_used="test",
            tokens=[
                OCRToken("SOUTH PACK INDUSTRIES", 0.99, [45, 45, 250, 62], [[45, 45], [250, 45], [250, 62], [45, 62]], page_index=0),
                OCRToken("TAX INVOICE", 0.99, [450, 45, 550, 62], [[450, 45], [550, 45], [550, 62], [450, 62]], page_index=0),
                OCRToken("Supplier GSTIN: 33AAACS1122K1ZT", 0.99, [45, 65, 260, 80], [[45, 65], [260, 65], [260, 80], [45, 80]], page_index=0),
                OCRToken("Bill To: ZENITH LOGISTICS LLP", 0.99, [45, 120, 260, 136], [[45, 120], [260, 120], [260, 136], [45, 136]], page_index=0),
            ],
        )
        p1 = PagePrediction(
            doc_id="mp1",
            page_index=1,
            status="ok",
            route_used="test",
            tokens=[
                OCRToken("Page 2", 0.99, [500, 120, 550, 136], [[500, 120], [550, 120], [550, 136], [500, 136]], page_index=1),
            ],
        )
        ext = extract_invoice_fields([p0, p1])
        self.assertEqual(ext["fields"]["supplier_name"], "SOUTH PACK INDUSTRIES")
        self.assertEqual(ext["fields"]["buyer_name"], "ZENITH LOGISTICS LLP")

    def test_automotive_fields_name_split_and_dealer_exclusion(self) -> None:
        self.assertEqual(split_customer_name("SIVASUDHA ."), ("SIVASUDHA", "SIVASUDHA", None))
        self.assertEqual(split_customer_name("Mr. PETER FRANCIS S"), ("PETER FRANCIS S", "PETER FRANCIS", "S"))
        self.assertEqual(split_customer_name("Mr. Subramaniam A R"), ("Subramaniam A R", "Subramaniam", "A R"))
        self.assertTrue(validate_pan("ABCPS1234D"))
        self.assertTrue(validate_mobile("9876500003"))
        self.assertTrue(validate_pincode("609606"))
        self.assertTrue(validate_chassis_vin("MA1AB2CD1T2K00001"))

        tokens = [
            OCRToken("Dealer GST No. : 33AABCA8398K1ZA", 0.99, [40, 20, 420, 40], [[40, 20], [420, 20], [420, 40], [40, 40]]),
            OCRToken("Dealer PAN No. : AABCA8398K", 0.99, [40, 45, 380, 65], [[40, 45], [380, 45], [380, 65], [40, 65]]),
            OCRToken("Email: customercare@oem.example.com", 0.99, [40, 70, 420, 90], [[40, 70], [420, 70], [420, 90], [40, 90]]),
            OCRToken("Sold To", 0.99, [40, 120, 120, 140], [[40, 120], [120, 120], [120, 140], [40, 140]]),
            OCRToken(":", 0.99, [180, 120, 190, 140], [[180, 120], [190, 120], [190, 140], [180, 140]]),
            OCRToken("MR. ARUN KUMAR M", 0.99, [205, 120, 430, 140], [[205, 120], [430, 120], [430, 140], [205, 140]]),
            OCRToken("Address", 0.99, [40, 150, 120, 170], [[40, 150], [120, 150], [120, 170], [40, 170]]),
            OCRToken(":", 0.99, [180, 150, 190, 170], [[180, 150], [190, 150], [190, 170], [180, 170]]),
            OCRToken("12/1 NAGAR POLLACHI COIMBATORE", 0.99, [205, 150, 560, 170], [[205, 150], [560, 150], [560, 170], [205, 170]]),
            OCRToken("Pin:642109,(M):9876500001 TAMIL NADU", 0.99, [205, 175, 560, 195], [[205, 175], [560, 175], [560, 195], [205, 195]]),
            OCRToken("PAN No : ABCPF5678H", 0.99, [40, 205, 280, 225], [[40, 205], [280, 205], [280, 225], [40, 225]]),
            OCRToken("PRICE OF ONE MARUTI WAGON R LXI CNG 1L 5MT", 0.99, [40, 250, 560, 270], [[40, 250], [560, 250], [560, 270], [40, 270]]),
            OCRToken("Chassis No.", 0.99, [40, 290, 150, 310], [[40, 290], [150, 290], [150, 310], [40, 310]]),
            OCRToken("Engine No.", 0.99, [260, 290, 360, 310], [[260, 290], [360, 290], [360, 310], [260, 310]]),
            OCRToken("MA3ABC72STJD00002", 0.99, [40, 315, 220, 335], [[40, 315], [220, 315], [220, 335], [40, 335]]),
            OCRToken("K15CN A100001", 0.99, [260, 315, 420, 335], [[260, 315], [420, 315], [420, 335], [260, 335]]),
        ]
        page = PagePrediction(doc_id="auto1", page_index=0, status="ok", route_used="test", tokens=tokens)
        ext = extract_invoice_fields([page])
        f = ext["fields"]
        self.assertEqual(f["customer_first_name"], "ARUN KUMAR")
        self.assertEqual(f["customer_last_name"], "M")
        self.assertEqual(f["customer_mobile"], "9876500001")
        self.assertEqual(f["pan_number"], "ABCPF5678H")
        self.assertEqual(f["pincode"], "642109")
        self.assertIsNone(f["email"])
        self.assertEqual(f["chassis_number"], "MA3ABC72STJD00002")
        self.assertEqual(f["engine_number"], "K15CN A100001")
        self.assertEqual(f["fuel_type"], "CNG")

    def test_oem_layouts_skoda_tata_nissan_pressana_toyota(self) -> None:
        def tok(text: str, x1: float, y1: float, x2: float, y2: float) -> OCRToken:
            return OCRToken(text=text, confidence=0.98, bbox_xyxy=[x1, y1, x2, y2], poly=[])

        # 1. Skoda-style Buyer (Bill to), PH.NO, Company PAN & dealer email exclusion, VIN skip in table
        skoda_page = PagePrediction(
            doc_id="skoda_syn",
            page_index=0,
            status="ok",
            route_used="ocr",
            tokens=[
                tok("COMPANY PAN NO:AAOCR0000A", 140, 60, 380, 75),
                tok("E-Mail : accounts@dealer.example.in", 140, 100, 400, 115),
                tok("Buyer (Bill to)", 40, 140, 160, 155),
                tok("RAVI V", 40, 160, 180, 175),
                tok("2/19G, MAIN ROAD, MADURAI-625107", 40, 180, 340, 195),
                tok("PH.NO:9123456780", 40, 200, 200, 215),
                tok("PAN NO:ZZZZZ1111Z", 40, 220, 220, 235),
                tok("Description of Goods", 120, 270, 280, 285),
                tok("MEXBPLPB1TG000001", 60, 295, 240, 310),
                tok("Slavia Monte Carlo 1.0 TSI AT", 60, 315, 290, 330),
                tok("ENGINE NO : FAD 000009", 60, 335, 260, 350),
            ],
        )
        sf, _ = extract_invoice_fields([skoda_page])["fields"], None
        self.assertEqual(sf["customer_name"], "RAVI V")
        self.assertEqual(sf["customer_mobile"], "9123456780")
        self.assertEqual(sf["pan_number"], "ZZZZZ1111Z")
        self.assertEqual(sf["pincode"], "625107")
        self.assertIsNone(sf["email"])
        self.assertEqual(sf["vehicle_make_model"], "Slavia Monte Carlo 1.0 TSI AT")
        self.assertEqual(sf["chassis_number"], "MEXBPLPB1TG000001")
        self.assertEqual(sf["engine_number"], "FAD 000009")

        # 2. Tata empty HSN(), dot engine 1.5CR..., and Nissan Ship To. Add + state+pincode joined
        tata_page = PagePrediction(
            doc_id="tata_syn",
            page_index=0,
            status="ok",
            route_used="native_pdf",
            tokens=[
                tok("To,", 40, 80, 70, 95),
                tok("Ms. MEENA DEVI", 40, 100, 200, 115),
                tok("NO:45 MAIN ROAD, PIN - 606001", 40, 120, 300, 135),
                tok("Product Code (5464) - HSN() TATA NEXON CREATIVE with Revotorq 1.5L", 40, 200, 520, 215),
                tok("Diesel Engine MT BS6PH2 ROYALE BLUE", 40, 220, 360, 235),
                tok("Chassis no : MAT000000SAPD0003", 180, 290, 420, 305),
                tok("Engine No : 1.5CR08NUXW00001", 440, 290, 680, 305),
            ],
        )
        tf = extract_invoice_fields([tata_page])["fields"]
        self.assertIn("TATA NEXON CREATIVE", tf["vehicle_make_model"])
        self.assertEqual(tf["engine_number"], "1.5CR08NUXW00001")
        self.assertEqual(tf["fuel_type"], "Diesel")

        nissan_page = PagePrediction(
            doc_id="nissan_syn",
            page_index=0,
            status="ok",
            route_used="ocr",
            tokens=[
                tok("Sold To-LESSEE", 40, 100, 180, 115),
                tok(": SURESH P", 200, 100, 320, 115),
                tok("Ship To. Add", 40, 140, 150, 155),
                tok(": PLOT 10, PONDICHERRY605007", 200, 140, 420, 155),
                tok("PAN No.", 460, 140, 520, 155),
                tok(": ABCDE1234F", 540, 140, 660, 155),
            ],
        )
        nf = extract_invoice_fields([nissan_page])["fields"]
        self.assertEqual(nf["pincode"], "605007")
        self.assertIn("PLOT 10", nf["address"])

        # 3. Business name preservation + Toyota -PAN suffix & Narration exclusion
        self.assertEqual(split_customer_name("SRI GANESH ELECTRICALS"), ("SRI GANESH ELECTRICALS", "SRI GANESH", "ELECTRICALS"))
        self.assertEqual(split_customer_name("Priya T M -ABCPN4321G"), ("Priya T M", "Priya", "T M"))

        # 4. Wide 3072px camera alignment, glued mobile ("9876500002Phone No:"), Volvo spaced pincode ("-638 009"), & Buyer's Detalls
        wide_page = PagePrediction(
            doc_id="wide_cam",
            page_index=0,
            status="ok",
            route_used="ocr",
            tokens=[
                tok("PAN No.:", 360, 860, 500, 900),
                tok("ZZZZZ9999Z", 980, 860, 1160, 900),
                tok("Phone No:", 360, 980, 520, 1020),
                tok("9876500002Phone No:", 990, 980, 1340, 1025),
                tok("Phone No:", 2400, 980, 2560, 1020),
                tok("Buyer's Detalls", 40, 1100, 160, 1120),
                tok("Priya T M -ZZZZZ9999Z", 40, 1125, 220, 1145),
                tok("Erode -638 009", 40, 1150, 200, 1170),
            ],
        )
        wf = extract_invoice_fields([wide_page])["fields"]
        self.assertEqual(wf["pan_number"], "ZZZZZ9999Z")
        self.assertEqual(wf["customer_mobile"], "9876500002")
        self.assertEqual(wf["customer_name"], "Priya T M")
        self.assertEqual(wf["pincode"], "638009")

        # 5. Pressana Bil To / Ship To fallback + MR.G / Mr: salutation strips
        self.assertEqual(split_customer_name("MR.G SENTHILKUMAR"), ("G SENTHILKUMAR", "G", "SENTHILKUMAR"))
        self.assertEqual(split_customer_name("Mr: DINESH PONNUSAMI"), ("DINESH PONNUSAMI", "DINESH", "PONNUSAMI"))
        bil_page = PagePrediction(
            doc_id="bil_to",
            page_index=0,
            status="ok",
            route_used="ocr",
            tokens=[
                tok("Bil To", 40, 120, 90, 140),
                tok(": Mr. MAHESH KUMAR", 180, 120, 380, 140),
                tok("B 504, UPPILIPALAYAM", 180, 150, 390, 170),
                tok("COIMBATORE TAMIL NADU 641015", 180, 175, 420, 195),
            ],
        )
        bf = extract_invoice_fields([bil_page])["fields"]
        self.assertEqual(bf["customer_name"], "MAHESH KUMAR")
        self.assertEqual(bf["pincode"], "641015")


if __name__ == "__main__":
    unittest.main()


class VehicleModelCleanupTests(unittest.TestCase):
    def test_removes_table_row_debris(self) -> None:
        from invoice_ocr.automotive_extractor import clean_vehicle_model as c

        self.assertEqual(c("MAHINDRA SUPRO PROFITTRUCK 87042100 1 520525.78"), "MAHINDRA SUPRO PROFITTRUCK")
        self.assertEqual(c("THAR ROXX MX1 D MT RWD STL BLK 87033291 1 962642.86"), "THAR ROXX MX1 D MT RWD STL BLK")
        self.assertEqual(
            c("TATA Punch Pure MT with Revotron 1.2L Petrol 4 466,092.68 466,092.68 Engine BS6PH2 ORCUS WHITE"),
            "TATA Punch Pure MT with Revotron 1.2L Petrol Engine BS6PH2 ORCUS WHITE",
        )
        self.assertIsNone(c("1 Uts11,35,000.00 Uts"))
        self.assertIsNone(c("MEXKPLPCOTG051894"))  # a VIN is not a model

    def test_keeps_real_model_numbers(self) -> None:
        from invoice_ocr.automotive_extractor import clean_vehicle_model as c

        for v in ("MAHINDRA XUV 700 AX7", "XUV7XO AX7 DSL MT 7 STR EWHT", "MARUTI S-PRESSO VXI 1L ISS AGS",
                  "Hyundai Creta 1.5 E 2024", "MAHINDRA SCORPIO-N Z8 4WD"):
            self.assertEqual(c(v), v)
