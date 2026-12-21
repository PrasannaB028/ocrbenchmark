"""Strict Decimal-based invoice arithmetic, GSTIN checksum, and duplicate validators.

Validators emit diagnostic flags only; they never overwrite or fabricate extracted values.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Sequence, Tuple

GSTIN_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_REGEX = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")
PAN_REGEX = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
PINCODE_REGEX = re.compile(r"^[1-9][0-9]{5}$")
MOBILE_REGEX = re.compile(r"^[6-9][0-9]{9}$")
VIN_CHASSIS_REGEX = re.compile(r"^[A-HJ-NPR-Z0-9]{17}$")


def validate_pan(pan: Optional[str]) -> bool:
    if not pan:
        return False
    return bool(PAN_REGEX.match(str(pan).strip().upper()))


def validate_mobile(mobile: Optional[str]) -> bool:
    if not mobile:
        return False
    return bool(MOBILE_REGEX.match(str(mobile).strip()))


def validate_pincode(pincode: Optional[str]) -> bool:
    if not pincode:
        return False
    return bool(PINCODE_REGEX.match(str(pincode).strip()))


def validate_chassis_vin(chassis: Optional[str]) -> bool:
    if not chassis:
        return False
    return bool(VIN_CHASSIS_REGEX.match(str(chassis).strip().upper()))


def to_decimal(val: Optional[str]) -> Optional[Decimal]:
    """Safely parse a normalized numeric string into Decimal, returning None if invalid."""
    if val is None:
        return None
    cleaned = str(val).strip().replace(",", "")
    if not cleaned:
        return None
    try:
        d = Decimal(cleaned)
        if not d.is_finite():
            return None
        return d
    except (InvalidOperation, ValueError):
        return None


def compute_gstin_check_digit(prefix14: str) -> str:
    """Compute official mod-36 GSTIN check character from the first 14 characters."""
    if len(prefix14) != 14:
        raise ValueError("GSTIN prefix must be exactly 14 characters.")
    total = 0
    for idx, ch in enumerate(prefix14):
        pos = GSTIN_ALPHABET.find(ch)
        if pos < 0:
            raise ValueError(f"Invalid GSTIN character {ch!r} at position {idx}.")
        factor = 2 if (idx % 2 == 1) else 1
        prod = pos * factor
        total += (prod // 36) + (prod % 36)
    rem = total % 36
    return GSTIN_ALPHABET[(36 - rem) % 36]


def validate_gstin(gstin: Optional[str]) -> Dict[str, Any]:
    """Validate Indian GSTIN regex pattern and mod-36 checksum."""
    if gstin is None or not str(gstin).strip():
        return {"present": False, "pattern_valid": None, "checksum_valid": None}
    norm = re.sub(r"\s+", "", str(gstin).upper())
    pattern_ok = bool(GSTIN_REGEX.match(norm))
    checksum_ok = False
    if pattern_ok:
        try:
            checksum_ok = compute_gstin_check_digit(norm[:14]) == norm[14]
        except ValueError:
            checksum_ok = False
    return {
        "present": True,
        "normalized": norm,
        "pattern_valid": pattern_ok,
        "checksum_valid": checksum_ok,
    }


def validate_invoice_extraction(
    fields: Dict[str, Any],
    line_items: Sequence[Dict[str, Any]],
    *,
    tolerance: Decimal = Decimal("0.05"),
) -> Dict[str, Any]:
    """Validate GSTINs, line-item math, tax consistency, and invoice grand total."""
    flags: List[str] = []

    supplier_gstin_res = validate_gstin(fields.get("supplier_gstin"))
    if supplier_gstin_res["present"]:
        if not supplier_gstin_res["pattern_valid"]:
            flags.append("invalid_supplier_gstin_pattern")
        elif not supplier_gstin_res["checksum_valid"]:
            flags.append("invalid_supplier_gstin_checksum")

    buyer_gstin_res = validate_gstin(fields.get("buyer_gstin"))
    if buyer_gstin_res["present"]:
        if not buyer_gstin_res["pattern_valid"]:
            flags.append("invalid_buyer_gstin_pattern")
        elif not buyer_gstin_res["checksum_valid"]:
            flags.append("invalid_buyer_gstin_checksum")

    line_math_checked = 0
    line_math_passed = 0
    line_taxable_sum = Decimal("0")
    line_taxables_complete = len(line_items) > 0

    for idx, item in enumerate(line_items):
        qty = to_decimal(item.get("quantity"))
        rate = to_decimal(item.get("unit_rate"))
        disc = to_decimal(item.get("discount")) or Decimal("0")
        taxable = to_decimal(item.get("taxable_amount"))
        line_total = to_decimal(item.get("line_total"))

        if taxable is not None:
            line_taxable_sum += taxable
        elif line_total is not None and qty is not None and rate is not None:
            line_taxables_complete = False
        else:
            line_taxables_complete = False

        if qty is not None and rate is not None and taxable is not None:
            line_math_checked += 1
            expected = qty * rate - disc
            if abs(expected - taxable) <= tolerance:
                line_math_passed += 1
            else:
                flags.append(f"line_{idx}_qty_rate_mismatch")
        elif qty is not None and rate is not None and line_total is not None:
            line_math_checked += 1
            expected = qty * rate - disc
            cgst_l = to_decimal(item.get("cgst_amount")) or Decimal("0")
            sgst_l = to_decimal(item.get("sgst_amount")) or Decimal("0")
            igst_l = to_decimal(item.get("igst_amount")) or Decimal("0")
            if abs((expected + cgst_l + sgst_l + igst_l) - line_total) <= tolerance:
                line_math_passed += 1
            else:
                flags.append(f"line_{idx}_total_mismatch")

    taxable_amt = to_decimal(fields.get("taxable_amount"))
    cgst = to_decimal(fields.get("cgst_amount")) or Decimal("0")
    sgst = to_decimal(fields.get("sgst_amount")) or Decimal("0")
    igst = to_decimal(fields.get("igst_amount")) or Decimal("0")
    cess = to_decimal(fields.get("cess_amount")) or Decimal("0")
    round_off = to_decimal(fields.get("round_off")) or Decimal("0")
    gross_total = to_decimal(fields.get("gross_total"))

    if (cgst > 0 or sgst > 0) and igst > 0:
        flags.append("mixed_cgst_sgst_and_igst")
    if (cgst > 0 or sgst > 0) and abs(cgst - sgst) > tolerance:
        flags.append("cgst_sgst_imbalance")

    if line_taxables_complete and taxable_amt is not None:
        if abs(line_taxable_sum - taxable_amt) > tolerance:
            flags.append("line_sum_vs_taxable_mismatch")

    header_math_checked = False
    header_math_passed: Optional[bool] = None
    if taxable_amt is not None and gross_total is not None:
        header_math_checked = True
        expected_gross = taxable_amt + cgst + sgst + igst + cess + round_off
        diff = abs(expected_gross - gross_total)
        if diff <= tolerance:
            header_math_passed = True
        else:
            header_math_passed = False
            flags.append("gross_total_arithmetic_mismatch")
    elif gross_total is None:
        flags.append("missing_gross_total")

    return {
        "supplier_gstin": supplier_gstin_res,
        "buyer_gstin": buyer_gstin_res,
        "line_math_checked": line_math_checked,
        "line_math_passed": line_math_passed,
        "header_math_checked": header_math_checked,
        "header_math_passed": header_math_passed,
        "arithmetic_valid": (len(flags) == 0) and header_math_checked and (header_math_passed is True),
        "flags": flags,
    }


def detect_duplicate_invoices(
    extracted_docs: Sequence[Tuple[str, Dict[str, Any]]],
) -> Dict[str, List[str]]:
    """Detect duplicate (supplier_key, invoice_number, invoice_date) across documents."""
    seen: Dict[Tuple[str, str, str], List[str]] = {}
    for doc_id, fields in extracted_docs:
        inv_no = (fields.get("invoice_number") or "").strip().upper()
        if not inv_no:
            continue
        sup = (fields.get("supplier_gstin") or fields.get("supplier_name") or "").strip().upper()
        date = (fields.get("invoice_date") or fields.get("invoice_date_raw") or "").strip()
        key = (sup, inv_no, date)
        seen.setdefault(key, []).append(doc_id)

    duplicates: Dict[str, List[str]] = {}
    for key, doc_ids in seen.items():
        if len(doc_ids) > 1:
            for d_id in doc_ids:
                duplicates[d_id] = [other for other in doc_ids if other != d_id]
    return duplicates
