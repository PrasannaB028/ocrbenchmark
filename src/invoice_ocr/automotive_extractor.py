"""General spatial extractor for automotive & customer invoice fields.

Extracts:
- customer_mobile (10-digit Indian mobile, excluding dealer header/toll-free/fax)
- pan_number (Customer 10-char PAN, excluding dealer PAN / dealer GSTIN PAN slice)
- customer_name, customer_first_name, customer_last_name
- address, pincode (6-digit Indian pincode from customer address block)
- email (Customer email only, excluding dealer/OEM letterhead emails)
- vehicle_make_model
- chassis_number (VIN / Chassis No.)
- engine_number (Engine / Motor No.)
- fuel_type (explicitly printed fuel type only; never guessed when absent)
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .pdf_native import sort_tokens_reading_order
from .schemas import FieldEvidence, OCRToken, PagePrediction

_PAN_RE = re.compile(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b")
_GSTIN_RE = re.compile(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][0-9A-Z]{3})\b")
_MOBILE_RE = re.compile(r"(?:\+?91[\s\-]*)?(?:0[\s\-]*)?([6-9]\d{4}[\s\-]?\d{5})\b")
_PINCODE_RE = re.compile(r"(?<!\d)([1-9]\d{5})(?!\d)")
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b")
_VIN_RE = re.compile(r"\b([A-HJ-NPR-Z0-9]{17})\b")
_VIN_SPACED_RE = re.compile(r"\b([A-Z0-9]{8,13})\s+([A-Z0-9]{4,9})\b")
_FUEL_EXPLICIT_RE = re.compile(r"\b(Petrol|Diesel|CNG|Electric|LPG|Plug[\-\s]?in\s*Hybrid|EV)\b", re.I)

_SALUTATION_RE = re.compile(r"^(?:Mr|Mrs|Ms|Miss|Dr|Shri|Smt|Sri|M/s)\.?\s+", re.I)
_TITLE_ONLY_RE = re.compile(
    r"^(?:MANAGING\s+PARTNER|PROPRIETOR|PARTNER|DIRECTOR|AUTHORIZED\s+SIGNATORY|LESSEE|LESSOR)$",
    re.I,
)
_DEALER_LINE_RE = re.compile(
    r"(?:dealer|registered\s*office|regional\s*office|toll\s*free|fax|web\s*:|"
    r"(?:dealer|office|company)\s*e-?mail|customercare@|for\s+[a-z\s]+(?:pvt|ltd|limited|motors|cars|auto)|"
    r"reach\s*out\s*to|suggestion|feedback|authorised\s*dealer|"
    r"\b(?:sales|info|support|care|desk|billing|enquiry)@)",
    re.I,
)
_PUNCT_ONLY_RE = re.compile(r"^[\s:\-|/.,]+$")


def _group_page_lines(tokens: Sequence[OCRToken]) -> List[List[OCRToken]]:
    if not tokens:
        return []
    all_lines: List[List[OCRToken]] = []
    for p_idx in sorted({t.page_index for t in tokens}):
        p_toks = sort_tokens_reading_order([t for t in tokens if t.page_index == p_idx])
        heights = [max(1.0, t.bbox_xyxy[3] - t.bbox_xyxy[1]) for t in p_toks]
        band = max(5.0, float(np.median(heights)) * 0.6)
        lines: List[List[OCRToken]] = []
        for tok in p_toks:
            yc = 0.5 * (tok.bbox_xyxy[1] + tok.bbox_xyxy[3])
            if not lines:
                lines.append([tok])
                continue
            prev_yc = float(np.mean([0.5 * (x.bbox_xyxy[1] + x.bbox_xyxy[3]) for x in lines[-1]]))
            if abs(yc - prev_yc) <= band:
                lines[-1].append(tok)
            else:
                lines.append([tok])
        for ln in lines:
            ln.sort(key=lambda t: t.bbox_xyxy[0])
        all_lines.extend(lines)
    return all_lines


def _split_segments(line: Sequence[OCRToken]) -> List[List[OCRToken]]:
    if len(line) <= 1:
        return [list(line)]
    heights = [max(1.0, t.bbox_xyxy[3] - t.bbox_xyxy[1]) for t in line]
    gap = max(35.0, float(np.median(heights)) * 2.5)
    segs: List[List[OCRToken]] = [[line[0]]]
    for tok in line[1:]:
        if tok.bbox_xyxy[0] - segs[-1][-1].bbox_xyxy[2] > gap:
            segs.append([tok])
        else:
            segs[-1].append(tok)
    return segs


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _strip_colon_prefix(text: str) -> str:
    return text.strip(" :-\t")


def _auto_is_dealer_line(text: str) -> bool:
    """True when text belongs to dealer letterhead/contact/footer rather than buyer details."""
    return bool(
        re.search(
            r"dealer|showroom|reg\.?\s*off|regional\s*office|registered\s*office|branch\s*name|"
            r"place\s*of\s*supply\s*:\s*no\b|tin\s*no|cin\s*no|tan\s*no|gstin/uin|"
            r"sidco\s*industrial|trichy\s*main|bypass\s*road|east\s*coast\s*road|mambazhapattu|villianur\s*main|"
            r"customercare@|toll\s*free|e-?mail\s*id\s*:|ph\s*:.*e-?mail\s*:|\b(?:pvt\.?\s*ltd|automobiles\s*private)\b",
            text,
            re.I,
        )
    )


_AUTO_PINCODE_RE = re.compile(r"(?<!\d)([1-9][0-9]{2}\s?[0-9]{3})(?!\d)")
_AUTO_MOBILE_RE = re.compile(r"(?:\+?91[\s\-]*)?([6-9][0-9]{4}[\s\-]?[0-9]{5})(?!\d)")
_BUSINESS_SUFFIX_RE = re.compile(
    r"\b(?:ELECTRICALS|ENTERPRISES|MOTORS|TRADERS|AGENCIES|INDUSTRIES|SYSTEMS|SOLUTIONS|"
    r"SERVICES|INFRA|EXPORTS|IMPORTS|WORKS|ASSOCIATES|BUILDERS|CONSTRUCTIONS|PHARMA|TEXTILES|"
    r"PIPES|HARDWARES|LLP|PVT|LTD)\b",
    re.I,
)
_PERSON_SALUTATION_RE = re.compile(r"^(?:Mr|Mrs|Ms|Miss|Dr|Smt|Shri)(?:\s*[:.,]\s*|\s+)", re.I)


def split_customer_name(raw_name: Optional[str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Normalize customer name and split cleanly into (clean_full, first_name, last_name)."""
    if not raw_name:
        return None, None, None
    txt = _clean_text(raw_name)
    # Strip trailing embedded PAN suffixes such as "Priya T M -ABCPN4321G"
    txt = re.sub(r"\s*[-–]\s*[A-Z]{5}[0-9]{4}[A-Z]\b.*$", "", txt).strip()
    if _BUSINESS_SUFFIX_RE.search(txt):
        txt = _PERSON_SALUTATION_RE.sub("", txt).strip()
    else:
        txt = _PERSON_SALUTATION_RE.sub("", txt).strip()
        txt = _SALUTATION_RE.sub("", txt).strip()
    txt = re.sub(r"[\s.,]+$", "", txt).strip()
    if not txt:
        return None, None, None

    parts = [p.strip(",.") for p in txt.split() if p.strip(",.")]
    if not parts:
        return None, None, None
    clean_full = " ".join(parts)
    if len(parts) == 1:
        return clean_full, parts[0], None

    trailing_initials = 0
    for tok in reversed(parts[1:]):
        if len(tok) == 1 and tok.isalpha():
            trailing_initials += 1
        else:
            break
    if trailing_initials >= 2 and trailing_initials < len(parts):
        split_idx = len(parts) - trailing_initials
        return clean_full, " ".join(parts[:split_idx]), " ".join(parts[split_idx:])

    return clean_full, " ".join(parts[:-1]), parts[-1]


def _find_all_spatial_values(
    indexed_tokens: List[Tuple[int, OCRToken]],
    label_re: re.Pattern[str],
    value_re: Optional[re.Pattern[str]] = None,
    *,
    exclude_label_re: Optional[re.Pattern[str]] = None,
    reject_value_re: Optional[re.Pattern[str]] = None,
    prefer_below: bool = False,
    max_right_dx: float = 420.0,
) -> List[FieldEvidence]:
    """Return ordered list of all candidate FieldEvidence matches for a label regex."""
    tokens = [t for _, t in indexed_tokens]
    if not tokens:
        return []
    page_w = max((t.bbox_xyxy[2] for t in tokens), default=1600.0)
    eff_right_dx = min(max(max_right_dx, page_w * 0.28), page_w * 0.48)
    lines = _group_page_lines(tokens)
    segments = [seg for ln in lines for seg in _split_segments(ln)]

    results: List[FieldEvidence] = []
    seen_vals = set()

    # 1. Inline within single segment
    for seg in segments:
        joined = _clean_text(" ".join(t.text for t in seg))
        if exclude_label_re and exclude_label_re.search(joined):
            continue
        m = label_re.search(joined)
        if not m:
            continue
        tail = _strip_colon_prefix(joined[m.end():])
        if not tail or _PUNCT_ONLY_RE.match(tail):
            continue
        if reject_value_re and reject_value_re.search(tail):
            continue
        if value_re is not None:
            vm = value_re.search(tail)
            if vm:
                val = _clean_text(vm.group(1))
                key = (seg[0].page_index, val)
                if key not in seen_vals:
                    seen_vals.add(key)
                    results.append(
                        FieldEvidence(
                            value=val,
                            raw_text=tail,
                            confidence=round(float(np.mean([t.confidence for t in seg])), 4),
                            page_index=seg[0].page_index,
                            method="auto_inline_seg",
                        )
                    )
        else:
            key = (seg[0].page_index, tail)
            if key not in seen_vals:
                seen_vals.add(key)
                results.append(
                    FieldEvidence(
                        value=tail,
                        raw_text=tail,
                        confidence=round(float(np.mean([t.confidence for t in seg])), 4),
                        page_index=seg[0].page_index,
                        method="auto_inline_seg",
                    )
                )

    # 2. Spatial neighbor search (right or below, skipping ':' tokens)
    for tok_idx, tok in indexed_tokens:
        if exclude_label_re and exclude_label_re.search(tok.text):
            continue
        if not label_re.search(tok.text):
            continue
        tx1, ty1, tx2, ty2 = tok.bbox_xyxy
        th = max(8.0, ty2 - ty1)
        tyc = 0.5 * (ty1 + ty2)
        txc = 0.5 * (tx1 + tx2)

        right_cands: List[Tuple[float, int, OCRToken]] = []
        below_cands: List[Tuple[float, int, OCRToken]] = []
        for cand_idx, cand in indexed_tokens:
            if cand_idx == tok_idx or cand.page_index != tok.page_index:
                continue
            ctext = cand.text.strip()
            if not ctext or _PUNCT_ONLY_RE.match(ctext):
                continue
            cx1, cy1, cx2, cy2 = cand.bbox_xyxy
            cyc = 0.5 * (cy1 + cy2)
            cxc = 0.5 * (cx1 + cx2)

            if cx1 >= tx2 - 4.0 and (cx1 - tx2) <= eff_right_dx and abs(cyc - tyc) <= th * 0.85:
                right_cands.append((cx1 - tx2, cand_idx, cand))
            elif cy1 >= ty2 - 4.0 and (cy1 - ty2) <= th * 2.8:
                x_overlap = min(cx2, tx2) - max(cx1, tx1)
                center_dist = abs(cxc - txc)
                if x_overlap > -25.0 or abs(cx1 - tx1) <= 45.0 or center_dist <= max(90.0, (tx2 - tx1) * 1.3):
                    score_dist = (cy1 - ty2) + 0.25 * center_dist
                    below_cands.append((score_dist, cand_idx, cand))

        pool = (
            (sorted(below_cands) + sorted(right_cands))
            if prefer_below
            else (sorted(right_cands) + sorted(below_cands))
        )
        for _, cand_idx, cand in pool:
            val_txt = _strip_colon_prefix(cand.text)
            if not val_txt or _PUNCT_ONLY_RE.match(val_txt):
                continue
            if reject_value_re and reject_value_re.search(val_txt):
                continue
            if value_re is not None:
                vm = value_re.search(val_txt)
                if vm:
                    val = _clean_text(vm.group(1))
                    key = (cand.page_index, val)
                    if key not in seen_vals:
                        seen_vals.add(key)
                        results.append(
                            FieldEvidence(
                                value=val,
                                raw_text=cand.text,
                                confidence=round(cand.confidence, 4),
                                page_index=cand.page_index,
                                source_tokens=[tok_idx, cand_idx],
                                method="auto_spatial_neighbor",
                            )
                        )
                    break
            else:
                key = (cand.page_index, val_txt)
                if key not in seen_vals:
                    seen_vals.add(key)
                    results.append(
                        FieldEvidence(
                            value=val_txt,
                            raw_text=cand.text,
                            confidence=round(cand.confidence, 4),
                            page_index=cand.page_index,
                            source_tokens=[tok_idx, cand_idx],
                            method="auto_spatial_neighbor",
                        )
                    )
                break
    return results


def _find_spatial_value(
    indexed_tokens: List[Tuple[int, OCRToken]],
    label_re: re.Pattern[str],
    value_re: Optional[re.Pattern[str]] = None,
    *,
    exclude_label_re: Optional[re.Pattern[str]] = None,
    reject_value_re: Optional[re.Pattern[str]] = None,
    prefer_below: bool = False,
    max_right_dx: float = 420.0,
) -> Optional[FieldEvidence]:
    cands = _find_all_spatial_values(
        indexed_tokens,
        label_re,
        value_re,
        exclude_label_re=exclude_label_re,
        reject_value_re=reject_value_re,
        prefer_below=prefer_below,
        max_right_dx=max_right_dx,
    )
    return cands[0] if cands else None


def _collect_dealer_pans(lines: Sequence[Sequence[OCRToken]]) -> Set[str]:
    """Identify dealer/company PANs strictly per horizontal column segment and letterhead header."""
    dealer_pans: Set[str] = set()
    segments = [seg for ln in lines for seg in _split_segments(ln)]

    # Find first buyer/customer section line index so top letterhead PANs cannot leak to buyer PAN
    first_buyer_idx = len(lines)
    for idx, ln in enumerate(lines):
        jtxt = _clean_text(" ".join(t.text for t in ln))
        if re.search(
            r"hirer\s*:|bill\s*to|buyer|sold\s*to|ship\s*to|customer\s*(?:name|code|id|details|det[ai]ll?s|info)|^to\s*,?$",
            jtxt,
            re.I,
        ):
            first_buyer_idx = idx
            break

    for l_idx, ln in enumerate(lines):
        ltxt = _clean_text(" ".join(t.text for t in ln))
        if l_idx < first_buyer_idx and not re.search(r"customer|buyer", ltxt, re.I):
            for gm in _GSTIN_RE.finditer(ltxt.upper()):
                dealer_pans.add(gm.group(1)[2:12])
            for pm in _PAN_RE.finditer(ltxt.upper()):
                if re.search(
                    r"dealer|company\s*pan|gst|gstin|state\s*code|tan\s*no|cin\s*no|"
                    r"schangalaya|schakralaya|ramani|eram|pressana|vignesh|prakar",
                    ltxt,
                    re.I,
                ):
                    dealer_pans.add(pm.group(1))

    for seg in segments:
        stxt = _clean_text(" ".join(t.text for t in seg))
        is_customer = bool(re.search(r"customer|cust\.?|bill\s*to|sold\s*to|buyer|pan/it", stxt, re.I))
        is_dealer = bool(
            re.search(
                r"company\s*pan|dealer\s*(?:gst\s*/\s*pan|pan\s*/\s*gst|pan|gst)|registered\s*office|regional\s*office|cin\s*[:|]|gstin/uin|"
                r"(?<!cust\s)(?<!customer\s)gst\s*no\.?|(?<!cust\s)(?<!customer\s)\bgstin\s*:",
                stxt,
                re.I,
            )
        )
        if is_dealer and not is_customer:
            for gm in _GSTIN_RE.finditer(stxt.upper()):
                dealer_pans.add(gm.group(1)[2:12])
            for pm in _PAN_RE.finditer(stxt.upper()):
                dealer_pans.add(pm.group(1))

    # Also catch two-token pairs ("Dealer PAN No." -> "AAKCA3452H", or "GST No.:" -> "34ACVFS5810P1ZB")
    for idx, ln in enumerate(lines):
        segs = _split_segments(ln)
        for s_i, seg in enumerate(segs):
            stxt = _clean_text(" ".join(t.text for t in seg))
            if re.search(r"^(?:dealer\s*(?:gst\s*/\s*pan|pan\s*/\s*gst|pan|gst)|company\s*pan|gst\s*no\.?:?)$", stxt, re.I) and not re.search(r"cust", stxt, re.I):
                if s_i + 1 < len(segs):
                    nxt_txt = _clean_text(" ".join(t.text for t in segs[s_i + 1])).upper()
                    for gm in _GSTIN_RE.finditer(nxt_txt):
                        dealer_pans.add(gm.group(1)[2:12])
                    for pm in _PAN_RE.finditer(nxt_txt):
                        dealer_pans.add(pm.group(1))
                if idx + 1 < len(lines):
                    # Check X-aligned token on next line
                    sx1 = seg[0].bbox_xyxy[0]
                    for t in lines[idx + 1]:
                        if abs(t.bbox_xyxy[0] - sx1) < 120:
                            for gm in _GSTIN_RE.finditer(t.text.upper()):
                                dealer_pans.add(gm.group(1)[2:12])
                            for pm in _PAN_RE.finditer(t.text.upper()):
                                dealer_pans.add(pm.group(1))
    return dealer_pans


def _extract_customer_pan(
    indexed_tokens: List[Tuple[int, OCRToken]],
    dealer_pans: Set[str],
) -> Optional[FieldEvidence]:
    # 1. Explicit Customer PAN / PAN/IT No first
    for label_rx in (
        re.compile(r"(?:customer|cust\.?)\s*pan\s*(?:no\.?)?\b|pan/it\s*(?:no\.?)?", re.I),
        re.compile(r"\bpan\s*(?:no\.?)?\b", re.I),
    ):
        cands = _find_all_spatial_values(
            indexed_tokens,
            label_rx,
            _PAN_RE,
            exclude_label_re=re.compile(r"dealer\s*pan|company\s*pan", re.I),
            max_right_dx=360.0,
        )
        for ev in cands:
            if ev.value:
                val = ev.value.upper()
                if val not in dealer_pans:
                    ev.value = val
                    return ev
    return None


def _extract_customer_mobile(
    indexed_tokens: List[Tuple[int, OCRToken]],
    lines: Sequence[Sequence[OCRToken]],
) -> Optional[FieldEvidence]:
    # Collect dealer header phone numbers to exclude from customer mobile
    dealer_phones: Set[str] = set()
    in_header = True
    for ln in lines:
        joined = _clean_text(" ".join(t.text for t in ln))
        if re.search(
            r"hirer\s*:|bill\s*to|buyer|sold\s*to|ship\s*to|billing\s*address|"
            r"customer\s*(?:code|name|details|det[ai]ll?s|info|id)|aadhar|pan\s*no|address\s*:|^to\s*,?$",
            joined,
            re.I,
        ):
            in_header = False
        if (in_header or _DEALER_LINE_RE.search(joined) or _auto_is_dealer_line(joined)) and not re.search(
            r"customer\s*mobile|\(M\)\s*:|address\s*:", joined, re.I
        ):
            for pm in re.finditer(r"(?:\+?91[\s\-]*)?([6-9]\d{4}[\s\-]?\d{5})(?!\d)", joined):
                dealer_phones.add(re.sub(r"\D", "", pm.group(1)))

    for label_rx in (
        re.compile(r"customer\s*mobile\s*(?:no\.?)?|mob(?:ile)?\s*(?:no\.?)?", re.I),
        re.compile(r"phone\s*(?:no\.?)?", re.I),
        re.compile(r"\bph\.?\s*(?:no\.?)?\b", re.I),
    ):
        cands = _find_all_spatial_values(
            indexed_tokens,
            label_rx,
            _AUTO_MOBILE_RE,
            exclude_label_re=re.compile(r"sales\s*consultant|dealer|showroom|reg\.?\s*off|sidco|trichy|bypass|fax", re.I),
            max_right_dx=450.0,
        )
        for ev in cands:
            if ev and ev.value:
                digits = re.sub(r"\D", "", ev.value)[-10:]
                if len(digits) == 10 and digits[0] in "6789" and digits not in dealer_phones:
                    ev.value = digits
                    return ev

    for ln in lines:
        joined = " ".join(t.text for t in ln)
        if _DEALER_LINE_RE.search(joined) or _auto_is_dealer_line(joined):
            continue
        m = re.search(r"(?:\(M\)|MOB|PH\.?\s*NO\.?)\s*[:.]?\s*(?:\+?91[\s\-]*)?([6-9]\d{4}[\s\-]?\d{5})\b", joined, re.I)
        if m:
            digits = re.sub(r"\D", "", m.group(1))
            if len(digits) == 10 and digits not in dealer_phones:
                return FieldEvidence(
                    value=digits,
                    raw_text=m.group(0),
                    confidence=round(float(np.mean([t.confidence for t in ln])), 4),
                    page_index=ln[0].page_index,
                    method="mob_tag_inline",
                )
    return None


def _extract_customer_name_and_address(
    indexed_tokens: List[Tuple[int, OCRToken]],
    lines: Sequence[Sequence[OCRToken]],
) -> Tuple[Optional[FieldEvidence], Optional[FieldEvidence], Optional[FieldEvidence]]:
    """Extract customer_name, customer address block, and pincode from customer section."""
    tokens = [t for _, t in indexed_tokens]
    page_w = max((t.bbox_xyxy[2] for t in tokens), default=1600.0)

    name_ev: Optional[FieldEvidence] = None
    name_reject = re.compile(
        r"^(?:customer|cust|details|lessor|lessee|ship|bill|sold|hirer|gstin|pan|address|phone|mobile|s/d/w|s/o|w/o|c/o|son\s*of|dispatched|"
        r"schangalaya|jain\s*cars|ramani|golden\s*mandhir|schakralaya|abt\s*limited|aadhi\s*cars|brd\s*car|prakar|pressana|eram\s*motors|"
        r"(?:cholamandalam|sundaram|shriram|hdfc|icici|axis|state\s*bank|canara|indian\s*overseas|idfc|indusind|kotak|bajaj)\b.*\b(?:bank|finance|investment|investement|ltd))",
        re.I,
    )
    for label_rx, excl_rx, pref_below in (
        (re.compile(r"customer\s*name", re.I), re.compile(r"signature|signatory", re.I), False),
        (re.compile(r"\bhirer\s*:?$", re.I), None, False),
        (re.compile(r"buyer\s*\(\s*bill\s*to\s*\)|buyer'?s?\s*det[ai]ll?s", re.I), None, True),
        (re.compile(r"lessor\s*/\s*bill\s*to|sold\s*to(?:\s*-?\s*lessee)?", re.I), re.compile(r"being\s*veh|narration", re.I), False),
        (re.compile(r"(?:bill|ship)\s*to\s*/\s*(?:lessor|lessee)", re.I), None, True),
        (re.compile(r"^\s*b[iae]l\s*l?\s*to\s*:?$", re.I), re.compile(r"lessor|add", re.I), False),
        (re.compile(r"^\s*ship\s*to\s*:?$", re.I), re.compile(r"lessee|add", re.I), False),
        (re.compile(r"^name\s*:?$", re.I), re.compile(r"registered|dealer|branch|sales|financier|batch|file", re.I), False),
    ):
        cand = _find_spatial_value(
            indexed_tokens,
            label_rx,
            exclude_label_re=excl_rx,
            reject_value_re=name_reject,
            prefer_below=pref_below,
            max_right_dx=450.0,
        )
        if cand and cand.value:
            cleaned_c = re.split(r"\b(?:Invoice\s*Date|Invoice\s*No|Order\s*No|Customer\s*Id|Dispatched)\b", cand.value, flags=re.I)[0].strip()
            if cleaned_c and not _TITLE_ONLY_RE.match(cleaned_c):
                cand.value = cleaned_c
                name_ev = cand
                break

    # Fallback: "To," header OR X-aligned line below "MANAGING PARTNER"
    if name_ev is None:
        for i, ln in enumerate(lines):
            segs = _split_segments(ln)
            for seg in segs:
                stxt = _strip_colon_prefix(" ".join(t.text for t in seg))
                if re.fullmatch(r"To\s*,?", stxt, re.I) and i + 1 < len(lines):
                    next_segs = _split_segments(lines[i + 1])
                    if next_segs:
                        cand_txt = _strip_colon_prefix(" ".join(t.text for t in next_segs[0]))
                        if cand_txt and not name_reject.search(cand_txt):
                            name_ev = FieldEvidence(
                                value=cand_txt,
                                raw_text=cand_txt,
                                confidence=round(float(np.mean([t.confidence for t in next_segs[0]])), 4),
                                page_index=next_segs[0][0].page_index,
                                method="below_to_anchor",
                            )
                            break
                if _TITLE_ONLY_RE.search(stxt) and i + 1 < len(lines):
                    title_x0 = seg[0].bbox_xyxy[0]
                    next_segs = _split_segments(lines[i + 1])
                    aligned = [s for s in next_segs if abs(s[0].bbox_xyxy[0] - title_x0) <= page_w * 0.12]
                    if aligned:
                        cand_txt = _strip_colon_prefix(" ".join(t.text for t in aligned[0]))
                        if cand_txt and not re.search(r"^(?:invoice|date|order|address)", cand_txt, re.I):
                            name_ev = FieldEvidence(
                                value=cand_txt,
                                raw_text=cand_txt,
                                confidence=round(float(np.mean([t.confidence for t in aligned[0]])), 4),
                                page_index=aligned[0][0].page_index,
                                method="below_title_anchor",
                            )
                            break
            if name_ev is not None:
                break

    # Extract multi-line customer address block with dynamic column boundary
    addr_ev: Optional[FieldEvidence] = None
    addr_stop_re = re.compile(
        r"^(?:state\b|state\s*code|place\s*of\s*supply|cust\.?\s*gstin|customer\s*(?:id|gst|pan|aadhar|mobile)|"
        r"a/c\s*code|pan\s*(?:no|/it)|phone\s*no|mobile\s*no|\bph\.?\s*(?:no\.?)?\b|mob\s*:|ship\s*to|shipping\s*address|delivery\s*at|"
        r"financed\s*by|sr\.?\s*no|particulars|hypothecation|invoice\s*no|gstin\s*:|contact\s*details|po\s*no|description\s*of\s*goods)",
        re.I,
    )
    addr_lines_collected: List[str] = []
    addr_confs: List[float] = []
    addr_page: Optional[int] = None

    for l_idx, ln in enumerate(lines):
        segs = _split_segments(ln)
        for s_i, seg in enumerate(segs):
            stxt = _clean_text(" ".join(t.text for t in seg))
            if _DEALER_LINE_RE.search(stxt) or _auto_is_dealer_line(stxt):
                continue
            is_addr_label = bool(re.match(r"^(?:Address|Ship\s*To\.?\s*Add(?:ress)?|Billing\s*Address)\s*:?(?:\s*(.*))?$", stxt, re.I))
            is_to_header = bool(re.fullmatch(r"(?:To\s*,?|Buyer\s*\(\s*bill\s*to\s*\)|Buyer'?s?\s*Det[ai]ll?s)", stxt, re.I))
            if not (is_addr_label or is_to_header):
                continue

            anchor_x0 = seg[0].bbox_xyxy[0]
            anchor_x_max = seg[-1].bbox_xyxy[2]
            # Dynamically find right boundary from any sibling column token (Ship To / Lessee / Invoice / second Address)
            col_x_limit = page_w * 0.54 if anchor_x0 < page_w * 0.35 else page_w + 50.0
            for later_ln in lines[max(0, l_idx - 12):min(len(lines), l_idx + 2)]:
                for ltok in later_ln:
                    lx0 = ltok.bbox_xyxy[0]
                    ltxt = ltok.text.strip()
                    if lx0 > anchor_x0 + page_w * 0.12 and re.search(
                        r"^(?:ship\s*to|lessee|shipping\s*address|delivery\s*address|invoice\s*(?:no|details)|customer\s*id|pan\s*no|address\s*:?|place\s*of\s*supply|dispatched)",
                        ltxt,
                        re.I,
                    ):
                        col_x_limit = min(col_x_limit, lx0 - 8.0)

            val_x_min = anchor_x0 - 15.0
            if is_addr_label:
                # Reconstruct only tokens strictly inside this column (< col_x_limit)
                left_addr_toks = [t for t in ln if anchor_x0 - 5.0 <= t.bbox_xyxy[0] < col_x_limit]
                col_line_txt = _clean_text(" ".join(t.text for t in left_addr_toks))
                inline_part = re.sub(r"^(?:Address|Ship\s*To\.?\s*Add(?:ress)?|Billing\s*Address)\s*:?\s*", "", col_line_txt, flags=re.I).strip(" :-\t")
                if (
                    inline_part
                    and not _PUNCT_ONLY_RE.match(inline_part)
                    and not _TITLE_ONLY_RE.match(inline_part)
                    and not (name_ev and name_ev.value and _clean_text(inline_part).lower() == _clean_text(name_ev.value).lower())
                ):
                    addr_lines_collected.append(inline_part)
                    addr_confs.extend(t.confidence for t in left_addr_toks)
                    for t in left_addr_toks:
                        if not re.match(r"^(?:Address|Ship\s*To\.?\s*Add(?:ress)?|Billing\s*Address)\s*:?$", t.text.strip(), re.I) and not _PUNCT_ONLY_RE.match(t.text):
                            val_x_min = min(val_x_min, t.bbox_xyxy[0] - 20.0)
                start_next = l_idx + 1
            else:
                start_next = l_idx + 2

            addr_page = seg[0].page_index
            sibling_skips = 0
            for follow_ln in lines[start_next:start_next + 10]:
                if follow_ln[0].page_index != addr_page:
                    break
                left_col_tokens = [t for t in follow_ln if t.bbox_xyxy[0] < col_x_limit]
                if left_col_tokens:
                    left_label_segs = _split_segments(left_col_tokens)
                    if left_label_segs:
                        left_txt = _strip_colon_prefix(" ".join(t.text for t in left_label_segs[0]))
                        if left_txt and addr_stop_re.match(left_txt):
                            break
                col_tokens = [t for t in follow_ln if val_x_min <= t.bbox_xyxy[0] < col_x_limit]
                if not col_tokens:
                    if not left_col_tokens and sibling_skips < 3 and any(t.bbox_xyxy[0] >= col_x_limit for t in follow_ln):
                        sibling_skips += 1
                        continue
                    break
                f_segs = _split_segments(col_tokens)
                chosen = f_segs[0]
                ftxt = _strip_colon_prefix(" ".join(t.text for t in chosen))
                if not ftxt or _PUNCT_ONLY_RE.match(ftxt):
                    continue
                if addr_stop_re.match(ftxt):
                    break
                if re.match(r"^(?:invoice\s*no|invoice\s*date|crn\s*:|order\s*no)", ftxt, re.I):
                    break
                if name_ev and name_ev.value and _clean_text(ftxt).lower() == _clean_text(name_ev.value).lower():
                    continue
                # Skip company name immediately above street address (e.g., "ZOOM ENERGY" right below JAYARAM)
                if not addr_lines_collected and len(ftxt.split()) <= 3 and ftxt.isupper() and not any(ch.isdigit() for ch in ftxt):
                    continue
                addr_lines_collected.append(ftxt)
                addr_confs.extend(t.confidence for t in chosen)
            if addr_lines_collected:
                break
        if addr_lines_collected:
            break

    # Fallback: address directly below customer name line (e.g., Volvo WhatsApp where Address: isn't labeled)
    if not addr_lines_collected and name_ev is not None:
        for l_idx, ln in enumerate(lines):
            segs = _split_segments(ln)
            for seg in segs:
                stxt = _clean_text(" ".join(t.text for t in seg))
                if name_ev.value and name_ev.value.lower() in stxt.lower() and not re.search(r"signature|signatory", stxt, re.I):
                    sx0 = seg[0].bbox_xyxy[0]
                    col_x_limit = page_w * 0.49 if sx0 < page_w * 0.4 else page_w + 50.0
                    addr_page = seg[0].page_index
                    for follow_ln in lines[l_idx + 1:l_idx + 6]:
                        if follow_ln[0].page_index != addr_page:
                            break
                        left_toks = [t for t in follow_ln if sx0 - 15.0 <= t.bbox_xyxy[0] < col_x_limit]
                        if not left_toks:
                            break
                        ftxt = _clean_text(" ".join(t.text for t in left_toks))
                        if addr_stop_re.match(ftxt) or re.match(r"^(?:phone|mobile|pan|s/d/w)\b", ftxt, re.I):
                            break
                        addr_lines_collected.append(ftxt)
                        addr_confs.extend(t.confidence for t in left_toks)
                    break
            if addr_lines_collected:
                break

    # Split-line state+pincode continuation (e.g., PETER.pdf "Mettur TAMIL NADU 636401")
    if addr_lines_collected and not _AUTO_PINCODE_RE.search(" ".join(addr_lines_collected)):
        matched_pincode_line = False
        for ln in lines[:25]:
            for seg in _split_segments([t for t in ln if t.bbox_xyxy[0] < page_w * 0.55]):
                joined = _clean_text(" ".join(t.text for t in seg))
                if not _DEALER_LINE_RE.search(joined) and re.search(r"TAMIL\s*NADU|PUDUCHERRY|PONDICHERRY|KERALA|KARNATAKA", joined, re.I) and _AUTO_PINCODE_RE.search(joined):
                    if not re.search(r"invoice|date|gstin|branch\s*name", joined, re.I):
                        addr_lines_collected.append(joined)
                        matched_pincode_line = True
                        break
            if matched_pincode_line:
                break

    pin_ev: Optional[FieldEvidence] = None
    if addr_lines_collected:
        full_addr = _clean_text(" ".join(addr_lines_collected))
        full_addr = re.sub(r"\s*,\s*", ", ", full_addr)
        full_addr = re.sub(r"(?:,\s*){2,}", ", ", full_addr).strip(" ,")
        conf = round(float(np.mean(addr_confs)), 4) if addr_confs else 1.0
        addr_ev = FieldEvidence(
            value=full_addr,
            raw_text=full_addr,
            confidence=conf,
            page_index=addr_page or 0,
            method="customer_address_block",
        )
        pm = _AUTO_PINCODE_RE.findall(full_addr)
        if pm:
            norm_pin = re.sub(r"\s+", "", pm[-1])
            pin_ev = FieldEvidence(
                value=norm_pin,
                raw_text=pm[-1],
                confidence=conf,
                page_index=addr_page or 0,
                method="address_pincode",
            )

    return name_ev, addr_ev, pin_ev


def _extract_customer_email(lines: Sequence[Sequence[OCRToken]]) -> Optional[FieldEvidence]:
    """Return customer email ONLY if present outside dealer/OEM letterhead & feedback lines."""
    in_header = True
    for ln in lines:
        joined = _clean_text(" ".join(t.text for t in ln))
        if re.search(r"hirer\s*:|bill\s*to|buyer|sold\s*to|customer\s*(?:name|details|info|id)|^to\s*,?$", joined, re.I):
            in_header = False
        if _DEALER_LINE_RE.search(joined) or _auto_is_dealer_line(joined):
            continue
        em = _EMAIL_RE.search(joined)
        if not em:
            continue
        addr = em.group(1)
        if in_header and re.search(r"e-?mail\s*:", joined, re.I):
            continue
        if re.search(
            r"customercare@|accounts@|finance\.|sales\.|info@|support@|crevignesh|"
            r"@.*(?:mahindra|skoda|vigneshnissan|erammotors|schangalayamotors|ramaniskoda)",
            addr,
            re.I,
        ):
            continue
        return FieldEvidence(
            value=addr,
            raw_text=joined,
            confidence=round(float(np.mean([t.confidence for t in ln])), 4),
            page_index=ln[0].page_index,
            method="customer_email",
        )
    return None


def _extract_vehicle_details(
    indexed_tokens: List[Tuple[int, OCRToken]],
    lines: Sequence[Sequence[OCRToken]],
) -> Dict[str, Optional[FieldEvidence]]:
    """Extract vehicle_make_model, chassis_number, engine_number, and explicit fuel_type."""
    out: Dict[str, Optional[FieldEvidence]] = {
        "vehicle_make_model": None,
        "chassis_number": None,
        "engine_number": None,
        "fuel_type": None,
    }

    # 1. Vehicle Make / Model
    _veh_reject_re = re.compile(
        r"^(?:hsn|sac|qty|quantity|rate|amount|taxable|selling|per|uom|\d+|(?:\d+\s+)?[A-HJ-NPR-Z0-9]{15,18})$",
        re.I,
    )
    model_ev = _find_spatial_value(
        indexed_tokens,
        re.compile(r"model\s*type|vehicle\s*model", re.I),
        reject_value_re=_veh_reject_re,
        prefer_below=False,
        max_right_dx=450.0,
    )
    if model_ev is None:
        model_ev = _find_spatial_value(
            indexed_tokens,
            re.compile(r"description\s*of\s*goods", re.I),
            reject_value_re=_veh_reject_re,
            prefer_below=True,
            max_right_dx=450.0,
        )
    if model_ev and model_ev.value and (
        re.search(r"\b(?:HSN|Quantity|Rate|Amount|Selling)\b", model_ev.value, re.I)
        or not re.search(r"[A-Za-z]{3,}", model_ev.value)
        or re.fullmatch(r"(?:\d+\s+)?[A-HJ-NPR-Z0-9]{15,18}", model_ev.value.strip(), re.I)
    ):
        model_ev = None

    if model_ev is None:
        for l_idx, ln in enumerate(lines):
            joined = _clean_text(" ".join(t.text for t in ln))
            m_po = re.search(r"(?:1\s*\)\s*)?price\s+o[ft]\s+one\s+(.+?)(?:\s+\d[\d,]*\.\d{2}|\s+\d{1,3}(?:,\d{3})+|$)", joined, re.I)
            if m_po:
                val = m_po.group(1).strip(" :-")
                if l_idx + 1 < len(lines):
                    nxt = _clean_text(" ".join(t.text for t in lines[l_idx + 1]))
                    if re.match(r"^\d\.\d\s*L\b", nxt, re.I) and not re.search(r"CHASSIS|ENGINE|HSN", nxt, re.I):
                        val = f"{val} {nxt}".strip()
                if val and not re.search(r"^\d+$", val):
                    model_ev = FieldEvidence(
                        value=val,
                        raw_text=joined,
                        confidence=round(float(np.mean([t.confidence for t in ln])), 4),
                        page_index=ln[0].page_index,
                        method="price_of_one_line",
                    )
                    break

            m_pc = re.search(r"Product\s*Code\s*\([^)]*\)\s*-\s*HSN\s*\([^)]*\)\s*(.+?)(?:\s+1\s+[\d,]+\.\d{2}|$)", joined, re.I)
            if m_pc:
                val = m_pc.group(1).strip()
                if l_idx + 1 < len(lines):
                    nxt = _clean_text(" ".join(t.text for t in lines[l_idx + 1]))
                    if re.search(r"Petrol|Diesel|Engine|BS6|CNG|Electric", nxt, re.I) and not re.search(r"SGST|CGST|IGST", nxt, re.I):
                        val = f"{val} {nxt}".strip()
                model_ev = FieldEvidence(
                    value=val,
                    raw_text=joined,
                    confidence=round(float(np.mean([t.confidence for t in ln])), 4),
                    page_index=ln[0].page_index,
                    method="product_code_line",
                )
                break

    if model_ev is None:
        header_noise = re.compile(r"^(?:HSN|Qty|Rate|Amt|Selling|Discount|Taxable|GST|Cess|Total|Amount|Value|per|Chassis|Engine)", re.I)
        for l_idx, ln in enumerate(lines):
            joined = _clean_text(" ".join(t.text for t in ln))
            if re.search(r"Product\s*Details|Description\s*of\s*Goods|ItemCode\s*/\s*Description|PARTICULARS", joined, re.I):
                for off in (1, 2, 3, 4):
                    if l_idx + off >= len(lines):
                        break
                    for seg in _split_segments(lines[l_idx + off]):
                        stxt = _clean_text(" ".join(t.text for t in seg))
                        stxt = re.sub(r"^\d+\.?\s+", "", stxt).strip()
                        if (
                            len(stxt) >= 6
                            and re.search(r"[A-Za-z]{3,}", stxt)
                            and not header_noise.search(stxt)
                            and not re.search(r"\bRate\s+Amt\b|price\s+o[ft]\s+one\b", stxt, re.I)
                            and not re.match(r"^\d+(?:\.\d+)?\s*(?:Uts|Nos|Qty|Pcs|Unit)\b", stxt, re.I)
                            and not re.fullmatch(r"[A-HJ-NPR-Z0-9]{15,18}", stxt.replace(" ", ""))
                        ):
                            m_inline_po = re.search(r"(?:1\s*\)\s*)?price\s+o[ft]\s+one\s+(.+)$", stxt, re.I)
                            model_ev = FieldEvidence(
                                value=(m_inline_po.group(1).strip() if m_inline_po else stxt),
                                raw_text=stxt,
                                confidence=round(float(np.mean([t.confidence for t in seg])), 4),
                                page_index=seg[0].page_index,
                                method="table_product_row",
                            )
                            break
                    if model_ev is not None:
                        break
            if model_ev is not None:
                break

    out["vehicle_make_model"] = model_ev

    # 2. Chassis Number (VIN)
    chassis_reject = re.compile(r"^(?:ENGINE|COLOR|COLOUR|KEY|HSN|EMISSION|CHASSIS|VIN|NO\.?)", re.I)
    chassis_ev = _find_spatial_value(
        indexed_tokens,
        re.compile(r"(?:chassis|chasis)\s*(?:no\.?|number)|(?:\bvin\b(?:\s*no\.?)?)|batch\s*name", re.I),
        _VIN_RE,
        reject_value_re=chassis_reject,
        prefer_below=False,
        max_right_dx=420.0,
    )
    if chassis_ev is None:
        for l_idx, ln in enumerate(lines):
            joined = _clean_text(" ".join(t.text for t in ln))
            if re.search(r"chassis|vin", joined, re.I) or (l_idx > 0 and re.search(r"chassis|vin", " ".join(t.text for t in lines[l_idx - 1]), re.I)):
                for sm in _VIN_SPACED_RE.finditer(joined.upper()):
                    combined = sm.group(1) + sm.group(2)
                    if _VIN_RE.match(combined):
                        chassis_ev = FieldEvidence(
                            value=combined,
                            raw_text=sm.group(0),
                            confidence=round(float(np.mean([t.confidence for t in ln])), 4),
                            page_index=ln[0].page_index,
                            method="spaced_vin_join",
                        )
                        break
            if chassis_ev is not None:
                break
    if chassis_ev is None:
        for idx, tok in indexed_tokens:
            if re.search(r"CRN|Invoice|Order|IRN|Ack", tok.text, re.I):
                continue
            vm = _VIN_RE.search(tok.text.upper())
            if vm and any(c.isdigit() for c in vm.group(1)) and any(c.isalpha() for c in vm.group(1)):
                chassis_ev = FieldEvidence(
                    value=vm.group(1),
                    raw_text=tok.text,
                    confidence=round(tok.confidence, 4),
                    page_index=tok.page_index,
                    source_tokens=[idx],
                    method="global_vin_scan",
                )
                break
    out["chassis_number"] = chassis_ev

    # 3. Engine Number (strip matched VIN/spaced VIN when CHASSIS+ENGINE share one OCR token)
    engine_reject = re.compile(
        r"^(?:CHASSIS|COLOR|COLOUR|KEY|HSN|EMISSION|NO\.?|ENGINE|MOTOR|BHARAT|MT\b|AT\b|BS6|DAYTONA|GREY|WHITE|BLACK)",
        re.I,
    )
    engine_val_re = re.compile(r"(?:Rear\s*Motor\s*No\.?\s*)?([A-Z0-9][A-Z0-9.\s]{4,45}[A-Z0-9])", re.I)
    engine_excl_re = re.compile(
        r"(?:\d(?:\.\d)?\s*L|Petrol|Diesel|CNG|Electric|Revotron|Revotorq|BS6)\s*Engine|Engine\s*CC",
        re.I,
    )
    engine_ev: Optional[FieldEvidence] = None
    for eng_lbl_rx in (
        re.compile(r"(?:engine|motor)\s*(?:no\.?|number)\b", re.I),
        re.compile(r"(?:engine|motor)\b", re.I),
    ):
        cand_eng = _find_spatial_value(
            indexed_tokens,
            eng_lbl_rx,
            engine_val_re,
            exclude_label_re=engine_excl_re,
            reject_value_re=engine_reject,
            prefer_below=False,
            max_right_dx=420.0,
        )
        if cand_eng and cand_eng.value:
            val_clean = cand_eng.value
            if chassis_ev and chassis_ev.value:
                val_clean = val_clean.replace(chassis_ev.value, "")
                val_clean = re.sub(r"^[A-Z0-9]{8,13}\s+[A-Z0-9]{4,9}\s+", "", val_clean.strip())
            val_clean = re.sub(r"\s+(?:Color|Colour|Key|HSN|Emission|BS6PH2|BS6).*$", "", val_clean, flags=re.I).strip(" .")
            if val_clean and any(c.isdigit() for c in val_clean) and not re.search(r"BS6PH|DAYTONA|WHITE|BLACK|GREY|^870\d{5}$", val_clean, re.I):
                cand_eng.value = val_clean
                engine_ev = cand_eng
                break
    out["engine_number"] = engine_ev

    # 4. Explicit Fuel Type (verbatim printed only)
    _fuel_explicit_re = re.compile(r"\b(Petrol|Diesel|CNG|Electric|EV|LPG|Hybrid|SMTHYBRID)\b", re.I)
    fuel_ev = _find_spatial_value(
        indexed_tokens,
        re.compile(r"fuel\s*(?:type)?", re.I),
        _fuel_explicit_re,
        max_right_dx=300.0,
    )
    if fuel_ev is None and model_ev and model_ev.value:
        fm = _fuel_explicit_re.search(model_ev.value)
        if fm:
            norm_fuel = fm.group(1).upper()
            canon_map = {
                "PETROL": "Petrol",
                "DIESEL": "Diesel",
                "CNG": "CNG",
                "ELECTRIC": "Electric",
                "EV": "Electric",
                "LPG": "LPG",
                "HYBRID": "Hybrid",
                "SMTHYBRID": "Hybrid",
            }
            fuel_ev = FieldEvidence(
                value=canon_map.get(norm_fuel, fm.group(1).title()),
                raw_text=model_ev.value,
                confidence=model_ev.confidence,
                page_index=model_ev.page_index,
                method="explicit_model_fuel_token",
            )
    if fuel_ev is None:
        for ln in lines:
            joined = _clean_text(" ".join(t.text for t in ln))
            m_fe = re.search(r"\b(Petrol|Diesel|CNG|Electric|LPG|Hybrid)\s+(?:Engine|Vehicle)\b", joined, re.I)
            if m_fe:
                fuel_ev = FieldEvidence(
                    value=m_fe.group(1).upper() if m_fe.group(1).upper() in {"CNG", "LPG"} else m_fe.group(1).title(),
                    raw_text=joined,
                    confidence=round(float(np.mean([t.confidence for t in ln])), 4),
                    page_index=ln[0].page_index,
                    method="explicit_engine_fuel_phrase",
                )
                break
    out["fuel_type"] = fuel_ev

    return out


_HSN_RE = re.compile(r"^\d{8}$")  # GST HSN codes are 8 digits (vehicles: chapter 87)
_AMOUNT_RE = re.compile(r"^(?:\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d{5,}\.\d{1,2})$")  # 4,66,092.68 / 520525.78
_EMBEDDED_AMOUNT_RE = re.compile(r"\d{1,3}(?:,\d{2,3})+\.\d{2}")
_UNIT_WORDS = {"UTS", "NOS", "NO", "QTY", "UNIT", "UNITS", "PCS"}
_VIN_ONLY_RE = re.compile(r"^(?=.*\d)(?=.*[A-Z])[A-Z0-9]{17}$")  # OCR may read 0 as O, so allow all letters


def clean_vehicle_model(raw: Optional[str]) -> Optional[str]:
    """Remove table-row debris (HSN code, quantity, prices, unit words) from a vehicle model string.

    "MAHINDRA SUPRO PROFITTRUCK 87042100 1 520525.78"  -> "MAHINDRA SUPRO PROFITTRUCK"
    "TATA Punch Pure MT 1.2L Petrol 4 466,092.68 466,092.68 Engine BS6PH2" -> "TATA Punch Pure MT 1.2L Petrol Engine BS6PH2"
    "1 Uts11,35,000.00 Uts" -> None ;  a bare 17-char VIN -> None
    Keeps model numbers such as "XUV 700", "1.2L", "N10", "7 STR".
    """
    if not raw:
        return None
    tokens = "".join(ch if ord(ch) < 128 else " " for ch in raw).split()
    for i, tok in enumerate(tokens):
        if _HSN_RE.match(tok) and i > 0:
            tokens = tokens[:i]  # everything after the HSN code is qty / rate / amount
            break
    out: List[str] = []
    for i, tok in enumerate(tokens):
        if _AMOUNT_RE.match(tok) or tok.upper() in _UNIT_WORDS:
            continue
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if re.fullmatch(r"\d{1,2}", tok) and (not nxt or _AMOUNT_RE.match(nxt) or _EMBEDDED_AMOUNT_RE.search(nxt)):
            continue  # quantity column right before an amount (or at the very end)
        tok = _EMBEDDED_AMOUNT_RE.sub("", tok)  # "Uts11,35,000.00" -> "Uts"
        if tok and tok.upper() not in _UNIT_WORDS:
            out.append(tok)
    cleaned = " ".join(out).strip(" -:,")
    if not re.search(r"[A-Za-z]{3,}", cleaned) or _VIN_ONLY_RE.match(cleaned.upper()):
        return None
    return cleaned


def extract_automotive_customer_fields(
    pages: Sequence[PagePrediction],
) -> Tuple[Dict[str, Optional[str]], Dict[str, FieldEvidence]]:
    """Extract all 12 automotive/customer fields from OCR/PDF PagePredictions."""
    indexed_tokens: List[Tuple[int, OCRToken]] = []
    for page in pages:
        if page.status != "ok":
            continue
        for tok in page.tokens:
            indexed_tokens.append((len(indexed_tokens), tok))

    tokens = [t for _, t in indexed_tokens]
    lines = _group_page_lines(tokens)
    dealer_pans = _collect_dealer_pans(lines)

    evidence: Dict[str, FieldEvidence] = {}

    name_ev, addr_ev, pin_ev = _extract_customer_name_and_address(indexed_tokens, lines)
    if name_ev and name_ev.value:
        clean_full, first_n, last_n = split_customer_name(name_ev.value)
        if clean_full:
            evidence["customer_name"] = FieldEvidence(
                value=clean_full,
                raw_text=name_ev.raw_text,
                confidence=name_ev.confidence,
                page_index=name_ev.page_index,
                source_tokens=name_ev.source_tokens,
                method=name_ev.method,
            )
        if first_n:
            evidence["customer_first_name"] = FieldEvidence(
                value=first_n,
                raw_text=name_ev.raw_text,
                confidence=name_ev.confidence,
                page_index=name_ev.page_index,
                source_tokens=name_ev.source_tokens,
                method="split_customer_name",
            )
        if last_n:
            evidence["customer_last_name"] = FieldEvidence(
                value=last_n,
                raw_text=name_ev.raw_text,
                confidence=name_ev.confidence,
                page_index=name_ev.page_index,
                source_tokens=name_ev.source_tokens,
                method="split_customer_name",
            )

    if addr_ev:
        evidence["address"] = addr_ev
    if pin_ev:
        evidence["pincode"] = pin_ev

    mob_ev = _extract_customer_mobile(indexed_tokens, lines)
    if mob_ev:
        evidence["customer_mobile"] = mob_ev

    pan_ev = _extract_customer_pan(indexed_tokens, dealer_pans)
    if pan_ev:
        evidence["pan_number"] = pan_ev

    email_ev = _extract_customer_email(lines)
    if email_ev:
        evidence["email"] = email_ev

    veh = _extract_vehicle_details(indexed_tokens, lines)
    for k, v in veh.items():
        if v is not None:
            evidence[k] = v

    model_ev = evidence.get("vehicle_make_model")
    if model_ev is not None:
        cleaned = clean_vehicle_model(model_ev.value)
        if cleaned:
            model_ev.value = cleaned
        else:
            del evidence["vehicle_make_model"]

    fields: Dict[str, Optional[str]] = {
        key: evidence[key].value if key in evidence else None
        for key in (
            "customer_mobile",
            "pan_number",
            "customer_name",
            "customer_first_name",
            "customer_last_name",
            "address",
            "pincode",
            "email",
            "vehicle_make_model",
            "chassis_number",
            "engine_number",
            "fuel_type",
        )
    }
    return fields, evidence
