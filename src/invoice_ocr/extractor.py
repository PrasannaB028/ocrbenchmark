"""Conservative spatial invoice field and line-item extractor.

Operates strictly on predicted OCR/PDF tokens and table grids; zero access to ground truth.
"""

from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .automotive_extractor import extract_automotive_customer_fields
from .pdf_native import sort_tokens_reading_order
from .schemas import FieldEvidence, LineItem, OCRToken, PagePrediction, TablePrediction

# Patterns
_GSTIN_CANDIDATE_RE = re.compile(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][0-9A-Z]{3})\b")
_DATE_PATTERNS = [
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}",
    r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}",
    r"\d{1,2}[-/\s](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?[-/\s,]*\d{2,4}",
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}",
]
_AMOUNT_RE = re.compile(
    r"(?:INR|Rs\.?|USD|EUR|[$₹€])?\s*([-+]?(?:\d{1,3}(?:,\d{2,3})+(?:\.\d{1,4})?|\d{1,3}(?:\s\d{3})+[.,]\d{1,4}|\d+(?:[.,]\d{1,4})?))(?![\d.])",
    re.I,
)
_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_HSN_RE = re.compile(r"\b(\d{4,8})\b")

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%d-%m-%y",
    "%d/%m/%y",
    "%d %b %Y",
    "%d-%b-%Y",
    "%d %B %Y",
    "%d-%B-%Y",
    "%d %b %y",
    "%b %d %Y",
    "%B %d %Y",
)


def normalize_date_str(raw: Optional[str]) -> Optional[str]:
    """Normalize common invoice date strings to ISO YYYY-MM-DD when unambiguous."""
    if not raw:
        return None
    cleaned = re.sub(r"\s+", " ", raw.strip().replace(",", "").replace(".", ""))
    cleaned = cleaned.replace("Sept", "Sep")
    for fmt in _DATE_FORMATS:
        try:
            dt = datetime.strptime(cleaned, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def parse_decimal_token(raw: Optional[str]) -> Optional[str]:
    """Parse an amount/quantity string cleanly into canonical Decimal string without guessing."""
    if not raw:
        return None
    m = _AMOUNT_RE.search(raw)
    if not m:
        m = _AMOUNT_RE.search(raw.replace(" ", ""))
    if not m:
        return None
    num_str = m.group(1).strip().replace(" ", "")
    if "," in num_str and "." not in num_str:
        # European decimal comma ("232,95" or "5640,17") vs integer thousands ("1,200")
        if re.fullmatch(r"[-+]?\d+,\d{2}", num_str):
            num_str = num_str.replace(",", ".")
        else:
            num_str = num_str.replace(",", "")
    else:
        num_str = num_str.replace(",", "")
    try:
        val = Decimal(num_str)
        if not val.is_finite():
            return None
        return format(val, "f")
    except (InvalidOperation, ValueError):
        return None


def _group_tokens_into_lines(tokens: Sequence[OCRToken]) -> List[List[OCRToken]]:
    """Cluster reading-order tokens into horizontal visual lines, strictly per page."""
    if not tokens:
        return []
    all_lines: List[List[OCRToken]] = []
    page_indices = sorted({t.page_index for t in tokens})
    for p_idx in page_indices:
        p_tokens = [t for t in tokens if t.page_index == p_idx]
        ordered = sort_tokens_reading_order(p_tokens)
        heights = [max(1.0, t.bbox_xyxy[3] - t.bbox_xyxy[1]) for t in ordered]
        band = max(5.0, float(np.median(heights)) * 0.6)

        lines: List[List[OCRToken]] = []
        for tok in ordered:
            yc = 0.5 * (tok.bbox_xyxy[1] + tok.bbox_xyxy[3])
            if not lines:
                lines.append([tok])
                continue
            prev_yc = float(np.mean([0.5 * (x.bbox_xyxy[1] + x.bbox_xyxy[3]) for x in lines[-1]]))
            if abs(yc - prev_yc) <= band:
                lines[-1].append(tok)
            else:
                lines.append([tok])
        for line in lines:
            line.sort(key=lambda t: t.bbox_xyxy[0])
        all_lines.extend(lines)
    return all_lines


def _split_line_segments(line: Sequence[OCRToken]) -> List[List[OCRToken]]:
    """Split a visual line into horizontal column segments when large X gaps exist."""
    if len(line) <= 1:
        return [list(line)]
    heights = [max(1.0, t.bbox_xyxy[3] - t.bbox_xyxy[1]) for t in line]
    gap_thresh = max(35.0, float(np.median(heights)) * 2.5)
    segments: List[List[OCRToken]] = [[line[0]]]
    for tok in line[1:]:
        prev = segments[-1][-1]
        if tok.bbox_xyxy[0] - prev.bbox_xyxy[2] > gap_thresh:
            segments.append([tok])
        else:
            segments[-1].append(tok)
    return segments


def _extract_after_label_in_line(
    line: Sequence[OCRToken],
    label_regex: re.Pattern[str],
    value_regex: Optional[re.Pattern[str]] = None,
) -> Optional[Tuple[str, float, List[int]]]:
    """Search within a single visual line (and right-side tokens) after matching a label."""
    joined = " ".join(t.text for t in line)
    m = label_regex.search(joined)
    if not m:
        return None

    # Check inline remainder after match first
    tail = joined[m.end():].strip(" :#-.\t")
    if tail:
        if value_regex is not None:
            vm = value_regex.search(tail)
            if vm:
                avg_conf = float(np.mean([t.confidence for t in line]))
                return vm.group(1).strip(), avg_conf, []
        else:
            avg_conf = float(np.mean([t.confidence for t in line]))
            return tail, avg_conf, []

    # Otherwise check individual tokens to the right of the label token
    for tok in line:
        tm = label_regex.search(tok.text)
        if tm:
            right_tokens = [x for x in line if x.bbox_xyxy[0] >= tok.bbox_xyxy[2] - 2.0]
            if right_tokens:
                cand_txt = " ".join(x.text for x in right_tokens).strip(" :#-\t")
                if value_regex is not None:
                    vm = value_regex.search(cand_txt)
                    if vm:
                        return vm.group(1).strip(), float(np.mean([x.confidence for x in right_tokens])), []
                elif cand_txt:
                    return cand_txt, float(np.mean([x.confidence for x in right_tokens])), []
    return None


def _extract_value_near_anchor(
    indexed_tokens: List[Tuple[int, OCRToken]],
    label_regex: re.Pattern[str],
    value_regex: Optional[re.Pattern[str]] = None,
    *,
    prefer_right_then_below: bool = True,
    exclude_regex: Optional[re.Pattern[str]] = None,
) -> Optional[FieldEvidence]:
    """Find label token/line and extract value inline, to the right, or immediately below."""
    # 1. Exact column-segment inline search first (prevents multi-column contamination),
    # then full visual line fallback for label + right-aligned amount rows
    tokens = [t for _, t in indexed_tokens]
    lines = _group_tokens_into_lines(tokens)
    segments = [seg for line in lines for seg in _split_line_segments(line)]

    for candidate_lines in (segments, lines):
        for line in candidate_lines:
            joined = " ".join(t.text for t in line)
            if exclude_regex and exclude_regex.search(joined):
                continue
            m = label_regex.search(joined)
            if not m:
                continue
            tail = joined[m.end():].strip(" :#-.\t")
            if tail:
                if value_regex is not None:
                    vm = value_regex.search(tail)
                    if vm:
                        return FieldEvidence(
                            value=vm.group(1).strip(),
                            raw_text=tail,
                            confidence=round(float(np.mean([t.confidence for t in line])), 4),
                            page_index=line[0].page_index,
                            method="inline_line",
                        )
                else:
                    return FieldEvidence(
                        value=tail,
                        raw_text=tail,
                        confidence=round(float(np.mean([t.confidence for t in line])), 4),
                        page_index=line[0].page_index,
                        method="inline_line",
                    )

    # 2. Spatial neighbor search (right or below) when label is its own token
    for tok_idx, tok in indexed_tokens:
        if exclude_regex and exclude_regex.search(tok.text):
            continue
        if not label_regex.search(tok.text):
            continue
        tx1, ty1, tx2, ty2 = tok.bbox_xyxy
        th = max(8.0, ty2 - ty1)
        tyc = 0.5 * (ty1 + ty2)

        right_cands: List[Tuple[float, int, OCRToken]] = []
        below_cands: List[Tuple[float, int, OCRToken]] = []
        for cand_idx, cand in indexed_tokens:
            if cand_idx == tok_idx or cand.page_index != tok.page_index:
                continue
            cx1, cy1, cx2, cy2 = cand.bbox_xyxy
            cyc = 0.5 * (cy1 + cy2)
            # Same row to the right
            if cx1 >= tx2 - 4.0 and abs(cyc - tyc) <= th * 0.75:
                right_cands.append((cx1 - tx2, cand_idx, cand))
            # Immediately below, overlapping horizontally
            elif cy1 >= ty2 - 2.0 and (cy1 - ty2) <= th * 2.5 and cx2 >= tx1 - 15.0 and cx1 <= tx2 + 60.0:
                below_cands.append((cy1 - ty2, cand_idx, cand))

        search_pool = (
            (sorted(right_cands) + sorted(below_cands))
            if prefer_right_then_below
            else (sorted(below_cands) + sorted(right_cands))
        )
        for _, cand_idx, cand in search_pool:
            if value_regex is not None:
                vm = value_regex.search(cand.text)
                if vm:
                    return FieldEvidence(
                        value=vm.group(1).strip(),
                        raw_text=cand.text,
                        confidence=round(cand.confidence, 4),
                        page_index=cand.page_index,
                        source_tokens=[tok_idx, cand_idx],
                        method="spatial_neighbor",
                    )
            else:
                if cand.text.strip():
                    return FieldEvidence(
                        value=cand.text.strip(),
                        raw_text=cand.text,
                        confidence=round(cand.confidence, 4),
                        page_index=cand.page_index,
                        source_tokens=[tok_idx, cand_idx],
                        method="spatial_neighbor",
                    )
    return None


def _extract_amount_field(
    indexed_tokens: List[Tuple[int, OCRToken]],
    label_regex: re.Pattern[str],
    *,
    exclude_regex: Optional[re.Pattern[str]] = None,
) -> Optional[FieldEvidence]:
    ev = _extract_value_near_anchor(
        indexed_tokens,
        label_regex,
        _AMOUNT_RE,
        prefer_right_then_below=True,
        exclude_regex=exclude_regex,
    )
    if ev is None or ev.value is None:
        return None
    dec_str = parse_decimal_token(ev.value)
    if dec_str is None:
        return None
    return FieldEvidence(
        value=dec_str,
        raw_text=ev.raw_text,
        confidence=ev.confidence,
        page_index=ev.page_index,
        source_tokens=ev.source_tokens,
        method=ev.method,
    )


def _extract_line_items_from_table_grid(
    grid: List[List[str]],
    page_index: int,
) -> List[LineItem]:
    """Parse line items from an HTML-derived 2D table grid."""
    if len(grid) < 2:
        return []
    header_idx = -1
    col_map: Dict[str, int] = {}
    for r_i, row in enumerate(grid[:4]):
        low = [c.lower().strip() for c in row]
        matches: Dict[str, int] = {}
        for c_i, cell in enumerate(low):
            if any(k in cell for k in ("hsn", "sac")):
                matches["hsn_sac"] = c_i
            elif any(k in cell for k in ("desc", "item", "particular", "product", "service")):
                matches["description"] = c_i
            elif "sku" in cell or "code" in cell:
                matches.setdefault("sku", c_i)
            elif any(k in cell for k in ("qty", "quantity")):
                matches["quantity"] = c_i
            elif "uom" in cell or cell == "unit":
                matches["uom"] = c_i
            elif any(k in cell for k in ("rate", "price", "unit price")):
                matches["unit_rate"] = c_i
            elif "disc" in cell:
                matches["discount"] = c_i
            elif "taxable" in cell:
                matches["taxable_amount"] = c_i
            elif "cgst" in cell:
                matches["cgst_amount"] = c_i
            elif "sgst" in cell:
                matches["sgst_amount"] = c_i
            elif "igst" in cell:
                matches["igst_amount"] = c_i
            elif "tax" in cell and "%" in cell:
                matches["tax_rate"] = c_i
            elif any(k in cell for k in ("amount", "total", "net")):
                matches.setdefault("line_total", c_i)
        if len(matches) >= 2 and ("description" in matches or "quantity" in matches or "line_total" in matches):
            header_idx = r_i
            col_map = matches
            break

    if header_idx < 0:
        return []

    items: List[LineItem] = []
    for r_i in range(header_idx + 1, len(grid)):
        row = grid[r_i]
        joined_row = " ".join(row).lower()
        if any(stop in joined_row for stop in ("subtotal", "sub total", "grand total", "total amount", "cgst", "sgst", "igst")) and "description" in col_map:
            desc_val = row[col_map["description"]].lower() if col_map["description"] < len(row) else ""
            if not desc_val or any(stop in desc_val for stop in ("total", "subtotal", "tax")):
                continue
        if not any(c.strip() for c in row):
            continue

        def _get(key: str) -> Optional[str]:
            ci = col_map.get(key)
            if ci is None or ci >= len(row):
                return None
            val = row[ci].strip()
            return val or None

        item = LineItem(
            row_index=len(items),
            hsn_sac=_get("hsn_sac"),
            description=_get("description"),
            sku=_get("sku"),
            quantity=parse_decimal_token(_get("quantity")),
            uom=_get("uom"),
            unit_rate=parse_decimal_token(_get("unit_rate")),
            discount=parse_decimal_token(_get("discount")),
            taxable_amount=parse_decimal_token(_get("taxable_amount")),
            cgst_amount=parse_decimal_token(_get("cgst_amount")),
            sgst_amount=parse_decimal_token(_get("sgst_amount")),
            igst_amount=parse_decimal_token(_get("igst_amount")),
            tax_rate=parse_decimal_token(_get("tax_rate")),
            line_total=parse_decimal_token(_get("line_total")),
            page_index=page_index,
        )
        # If table had an Amount/Total column without separate Taxable column and no per-row tax, keep both cleanly
        if item.description or item.line_total or item.taxable_amount:
            items.append(item)
    return items


def _extract_line_items_from_tokens(pages: Sequence[PagePrediction]) -> List[LineItem]:
    """Spatial header-column alignment fallback over raw OCR/PDF tokens when no HTML table exists."""
    items: List[LineItem] = []
    header_kw = {
        "description": re.compile(r"\b(description|particulars|item|product|service)\b", re.I),
        "hsn_sac": re.compile(r"\b(hsn|sac|hsn/sac)\b", re.I),
        "sku": re.compile(r"\b(sku|item\s*code)\b", re.I),
        "quantity": re.compile(r"\b(qty|quantity)\b", re.I),
        "uom": re.compile(r"\b(uom|unit)\b", re.I),
        "unit_rate": re.compile(r"\b(rate|unit\s*price|price)\b", re.I),
        "discount": re.compile(r"\b(disc|discount)\b", re.I),
        "taxable_amount": re.compile(r"\b(taxable|taxable\s*val(?:ue)?|taxable\s*amt)\b", re.I),
        "line_total": re.compile(r"\b(amount|total|line\s*total)\b", re.I),
    }
    stop_row_re = re.compile(r"\b(sub\s*total|subtotal|taxable\s*amount|grand\s*total|cgst|sgst|igst|round\s*off|total\s*tax|amount\s*in\s*words)\b", re.I)

    for page in pages:
        if page.status != "ok" or not page.tokens:
            continue
        lines = _group_tokens_into_lines(page.tokens)
        col_centers: Dict[str, Tuple[float, float]] = {}
        header_line_idx = -1

        for l_idx, line in enumerate(lines):
            found: Dict[str, Tuple[float, float]] = {}
            for tok in line:
                for col_name, rx in header_kw.items():
                    if rx.search(tok.text):
                        found[col_name] = (tok.bbox_xyxy[0], tok.bbox_xyxy[2])
                        break
            if len(found) >= 3 and ("description" in found or "quantity" in found):
                col_centers = found
                header_line_idx = l_idx
                break

        if header_line_idx < 0:
            continue

        # Sort detected columns left-to-right to assign non-overlapping horizontal intervals
        sorted_cols = sorted(col_centers.items(), key=lambda kv: 0.5 * (kv[1][0] + kv[1][1]))
        col_ranges: List[Tuple[str, float, float]] = []
        for idx, (name, (x0, x1)) in enumerate(sorted_cols):
            left_bound = 0.0 if idx == 0 else 0.5 * (sorted_cols[idx - 1][1][1] + x0)
            right_bound = 1e9 if idx == len(sorted_cols) - 1 else 0.5 * (x1 + sorted_cols[idx + 1][1][0])
            col_ranges.append((name, left_bound, right_bound))

        for line in lines[header_line_idx + 1:]:
            joined = " ".join(t.text for t in line)
            if stop_row_re.search(joined):
                break
            row_vals: Dict[str, List[str]] = {}
            for tok in line:
                xc = 0.5 * (tok.bbox_xyxy[0] + tok.bbox_xyxy[2])
                for col_name, lb, rb in col_ranges:
                    if lb <= xc < rb:
                        row_vals.setdefault(col_name, []).append(tok.text.strip())
                        break
            if not row_vals:
                continue
            desc = " ".join(row_vals.get("description", [])).strip() or None
            qty = parse_decimal_token(" ".join(row_vals.get("quantity", [])))
            rate = parse_decimal_token(" ".join(row_vals.get("unit_rate", [])))
            taxable = parse_decimal_token(" ".join(row_vals.get("taxable_amount", [])))
            total = parse_decimal_token(" ".join(row_vals.get("line_total", [])))
            if not (desc or qty or total or taxable):
                continue
            # Ignore pure rule/divider or header-continuation noise without numeric content
            if qty is None and rate is None and total is None and taxable is None:
                continue
            items.append(
                LineItem(
                    row_index=len(items),
                    hsn_sac=(" ".join(row_vals.get("hsn_sac", [])).strip() or None),
                    description=desc,
                    sku=(" ".join(row_vals.get("sku", [])).strip() or None),
                    quantity=qty,
                    uom=(" ".join(row_vals.get("uom", [])).strip() or None),
                    unit_rate=rate,
                    discount=parse_decimal_token(" ".join(row_vals.get("discount", []))),
                    taxable_amount=taxable,
                    line_total=total,
                    page_index=page.page_index,
                )
            )
    return items


def extract_invoice_fields(pages: Sequence[PagePrediction]) -> Dict[str, Any]:
    """Extract canonical invoice fields + line items across all pages of an invoice."""
    indexed_tokens: List[Tuple[int, OCRToken]] = []
    all_tables: List[Tuple[int, TablePrediction]] = []
    for page in pages:
        if page.status != "ok":
            continue
        for tok in page.tokens:
            indexed_tokens.append((len(indexed_tokens), tok))
        for tbl in page.tables:
            all_tables.append((page.page_index, tbl))

    evidence: Dict[str, FieldEvidence] = {}

    # 1. Invoice Number (preserve leading zeros!)
    inv_no = _extract_value_near_anchor(
        indexed_tokens,
        re.compile(r"(?:tax\s*)?invoice\s*(?:no\.?|number|#)|bill\s*no\.?|inv\s*no\.?", re.I),
        re.compile(r"([A-Za-z0-9][A-Za-z0-9\-/]{1,31})"),
        exclude_regex=re.compile(r"invoice\s*date|invoice\s*total|invoice\s*value", re.I),
    )
    if inv_no:
        evidence["invoice_number"] = inv_no

    # 2. Invoice Date (keep both raw and ISO normalized)
    date_pattern = re.compile(r"\b(" + "|".join(_DATE_PATTERNS) + r")\b", re.I)
    inv_date = _extract_value_near_anchor(
        indexed_tokens,
        re.compile(r"(?:invoice\s*date|inv\s*date|bill\s*date|dated|date)", re.I),
        date_pattern,
        exclude_regex=re.compile(r"due\s*date|po\s*date|order\s*date", re.I),
    )
    if inv_date and inv_date.value:
        iso = normalize_date_str(inv_date.value)
        evidence["invoice_date_raw"] = FieldEvidence(
            value=inv_date.value,
            raw_text=inv_date.raw_text,
            confidence=inv_date.confidence,
            page_index=inv_date.page_index,
            source_tokens=inv_date.source_tokens,
            method=inv_date.method,
        )
        evidence["invoice_date"] = FieldEvidence(
            value=iso or inv_date.value,
            raw_text=inv_date.value,
            confidence=inv_date.confidence,
            page_index=inv_date.page_index,
            source_tokens=inv_date.source_tokens,
            method=inv_date.method,
        )

    # 3. PO Number
    po_no = _extract_value_near_anchor(
        indexed_tokens,
        re.compile(r"(?:p\.?\s*o\.?\s*(?:no\.?|number|#)|purchase\s*order\s*(?:no\.?|#)?)", re.I),
        re.compile(r"([A-Za-z0-9][A-Za-z0-9\-/]{1,31})"),
    )
    if po_no:
        evidence["po_number"] = po_no

    # 4. GSTINs (label-guided first, then ordered GSTIN candidate fallback)
    sup_gstin = _extract_value_near_anchor(
        indexed_tokens,
        re.compile(r"(?:supplier|seller|vendor)?\s*gstin(?:/uin)?|gst\s*no\.?", re.I),
        _GSTIN_CANDIDATE_RE,
        exclude_regex=re.compile(r"(?:buyer|customer|recipient|bill\s*to|ship\s*to)\s*gstin", re.I),
    )
    buy_gstin = _extract_value_near_anchor(
        indexed_tokens,
        re.compile(r"(?:buyer|customer|recipient|bill\s*to)\s*gstin(?:/uin)?", re.I),
        _GSTIN_CANDIDATE_RE,
    )
    # Fallback: scan all GSTIN candidates in top-to-bottom order
    all_gstins: List[Tuple[int, OCRToken, str]] = []
    for idx, tok in indexed_tokens:
        for gm in _GSTIN_CANDIDATE_RE.finditer(tok.text.upper()):
            val = gm.group(1)
            if not any(g[2] == val for g in all_gstins):
                all_gstins.append((idx, tok, val))
    if sup_gstin:
        evidence["supplier_gstin"] = sup_gstin
    elif all_gstins:
        idx, tok, val = all_gstins[0]
        evidence["supplier_gstin"] = FieldEvidence(
            value=val,
            raw_text=tok.text,
            confidence=round(tok.confidence, 4),
            page_index=tok.page_index,
            source_tokens=[idx],
            method="ordered_gstin_fallback",
        )
    if buy_gstin:
        evidence["buyer_gstin"] = buy_gstin
    elif len(all_gstins) >= 2:
        sup_val = evidence.get("supplier_gstin").value if "supplier_gstin" in evidence else None
        for idx, tok, val in all_gstins:
            if val != sup_val:
                evidence["buyer_gstin"] = FieldEvidence(
                    value=val,
                    raw_text=tok.text,
                    confidence=round(tok.confidence, 4),
                    page_index=tok.page_index,
                    source_tokens=[idx],
                    method="ordered_gstin_fallback",
                )
                break

    # 5. Supplier & Buyer names
    sup_name = _extract_value_near_anchor(
        indexed_tokens,
        re.compile(r"(?:supplier|seller|vendor)\s*(?:name)?", re.I),
        prefer_right_then_below=False,
        exclude_regex=re.compile(r"gstin|gst\s*no|address|code|state|client|buyer|customer", re.I),
    )
    if sup_name:
        evidence["supplier_name"] = sup_name
    else:
        # Conservative top-header line heuristic (first non-boilerplate line on page 0)
        p0_tokens = [t for _, t in indexed_tokens if t.page_index == 0]
        p0_lines = _group_tokens_into_lines(p0_tokens)
        for line in p0_lines[:4]:
            for seg in _split_line_segments(line):
                txt = " ".join(t.text for t in seg).strip()
                if not txt:
                    continue
                if re.fullmatch(r"(?:tax\s*)?invoice|bill\s*of\s*supply|credit\s*note|original\s*for\s*recipient", txt, re.I):
                    continue
                if re.search(r"(?:invoice\s*no|gstin|date\s*:)", txt, re.I):
                    continue
                evidence["supplier_name"] = FieldEvidence(
                    value=txt,
                    raw_text=txt,
                    confidence=round(float(np.mean([t.confidence for t in seg])), 4),
                    page_index=0,
                    method="top_header_line",
                )
                break
            if "supplier_name" in evidence:
                break

    buy_name = _extract_value_near_anchor(
        indexed_tokens,
        re.compile(r"(?:bill\s*to|billed\s*to|buyer|customer|client|recipient)\s*(?:name)?", re.I),
        prefer_right_then_below=False,
        exclude_regex=re.compile(r"seller|supplier|vendor|gstin|tax\s*id|address|invoice", re.I),
    )
    if buy_name:
        evidence["buyer_name"] = buy_name

    # 6. Financial summary amounts (Decimal strings)
    taxable = _extract_amount_field(
        indexed_tokens,
        re.compile(r"(?:taxable\s*(?:amount|value|amt)|sub\s*-?\s*total|subtotal)", re.I),
    )
    if taxable:
        evidence["taxable_amount"] = taxable

    cgst = _extract_amount_field(
        indexed_tokens,
        re.compile(r"cgst(?:\s*@?\s*\d+(?:\.\d+)?\s*%?)?", re.I),
        exclude_regex=re.compile(r"sgst|igst", re.I),
    )
    if cgst:
        evidence["cgst_amount"] = cgst

    sgst = _extract_amount_field(
        indexed_tokens,
        re.compile(r"sgst(?:\s*@?\s*\d+(?:\.\d+)?\s*%?)?", re.I),
        exclude_regex=re.compile(r"cgst|igst", re.I),
    )
    if sgst:
        evidence["sgst_amount"] = sgst

    igst = _extract_amount_field(
        indexed_tokens,
        re.compile(r"igst(?:\s*@?\s*\d+(?:\.\d+)?\s*%?)?", re.I),
    )
    if igst:
        evidence["igst_amount"] = igst

    cess = _extract_amount_field(
        indexed_tokens,
        re.compile(r"\bcess\b", re.I),
    )
    if cess:
        evidence["cess_amount"] = cess

    round_off = _extract_amount_field(
        indexed_tokens,
        re.compile(r"round\s*-?\s*off|rounding", re.I),
    )
    if round_off:
        evidence["round_off"] = round_off

    gross = _extract_amount_field(
        indexed_tokens,
        re.compile(r"(?:grand\s*total|total\s*invoice\s*value|invoice\s*total|net\s*payable|total\s*amount(?:\s*payable)?)", re.I),
        exclude_regex=re.compile(r"sub\s*-?\s*total|taxable|total\s*tax|total\s*qty", re.I),
    )
    if gross is None:
        # Fallback for summary row labeled "Total" where multiple amounts sit on the same line ([Net, VAT, Gross])
        tokens_only = [t for _, t in indexed_tokens]
        for ln in reversed(_group_tokens_into_lines(tokens_only)):
            joined = " ".join(t.text for t in ln)
            if re.search(r"\bTotal\b", joined, re.I) and not re.search(r"sub\s*-?\s*total|qty|items", joined, re.I):
                amts = list(_AMOUNT_RE.finditer(joined))
                if amts:
                    dec = parse_decimal_token(amts[-1].group(0))
                    if dec is not None:
                        gross = FieldEvidence(
                            value=dec,
                            raw_text=amts[-1].group(0),
                            confidence=round(float(np.mean([t.confidence for t in ln])), 4),
                            page_index=ln[0].page_index,
                            method="summary_total_rightmost",
                        )
                        break
    if gross:
        evidence["gross_total"] = gross

    # 7. Tax rate (%)
    for idx, tok in indexed_tokens:
        if re.search(r"(?:cgst|sgst|igst|gst|tax)", tok.text, re.I):
            pm = _PCT_RE.search(tok.text)
            if pm:
                evidence["tax_rate"] = FieldEvidence(
                    value=pm.group(1),
                    raw_text=tok.text,
                    confidence=round(tok.confidence, 4),
                    page_index=tok.page_index,
                    source_tokens=[idx],
                    method="percent_token",
                )
                break

    # 8. Line items: prefer HTML tables when available, else spatial OCR column alignment
    line_items: List[LineItem] = []
    for p_idx, tbl in all_tables:
        line_items.extend(_extract_line_items_from_table_grid(tbl.grid, p_idx))
    if not line_items:
        line_items = _extract_line_items_from_tokens(pages)

    auto_fields, auto_evidence = extract_automotive_customer_fields(pages)
    for k, ev in auto_evidence.items():
        evidence.setdefault(k, ev)

    scalar_fields: Dict[str, Optional[str]] = {
        key: evidence[key].value if key in evidence else None
        for key in (
            "invoice_number",
            "invoice_date",
            "invoice_date_raw",
            "supplier_name",
            "supplier_gstin",
            "buyer_name",
            "buyer_gstin",
            "po_number",
            "taxable_amount",
            "cgst_amount",
            "sgst_amount",
            "igst_amount",
            "cess_amount",
            "tax_rate",
            "round_off",
            "gross_total",
        )
    }
    scalar_fields.update(auto_fields)
    return {
        "fields": scalar_fields,
        "evidence": {k: v.to_dict() for k, v in evidence.items()},
        "line_items": [item.to_dict() for item in line_items],
    }
