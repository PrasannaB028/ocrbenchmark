"""Machine-readable description of the API (``GET /openapi.json``). Field names come from the code, so they cannot go out of date."""

from __future__ import annotations

from typing import Any, Dict

from .documents import _EXTRA, _HSRP_TITLES
from .form import FORM_ITEMS, RC_LAYOUT

ERRORS = {
    "unsupported_document": (422, "Not a Form 20, RC or HSRP"),
    "wrong_document": (422, "Another accepted document than the one asked for with ?type="),
    "incomplete_form20": (422, "Only the last page of a Form 20 was sent"),
    "empty_form20": (422, "The Form 20 is blank or cannot be read"),
    "unreadable_file": (422, "The file is damaged, locked or not what its name says"),
    "bad_request": (400, "No file, not multipart, too many files or a wrong ?type="),
    "unauthorized": (401, "X-API-Key is missing or wrong"),
    "file_too_large": (413, "The upload is larger than the server allows"),
    "unsupported_file_type": (415, "File extension is not supported"),
    "server_busy": (503, "Queue is full: send again after Retry-After seconds"),
    "internal_error": (500, "Unexpected server error"),
}


def spec(model_id: str) -> Dict[str, Any]:
    ref = lambda name: {"$ref": f"#/components/schemas/{name}"}
    group = lambda names: {"type": "object", "additionalProperties": ref("Field"),
                           "properties": {k: {"allOf": [ref("Field")], "description": label} for k, label in names.items()}}
    text, codes = {"type": "string"}, {}
    for code, (http, why) in ERRORS.items():
        codes.setdefault(http, []).append(f"`{code}`: {why}")
    failure = lambda http: {"description": "; ".join(codes[http]), "content": {"application/json": {"schema": ref("Error")}}}
    return {
        "openapi": "3.0.3",
        "info": {"title": "Form 20 / RC / HSRP reader", "version": model_id,
                 "description": "Reads Form 20, RC and HSRP papers (PDF or photo). Any other document is refused."},
        "paths": {
            "/health": {"get": {"summary": "Is the server ready", "operationId": "health", "responses": {"200": {"description": "Ready"}}}},
            "/v1/form20": {"post": {
                "summary": "Read one document", "operationId": "readDocument", "security": [{}, {"apiKey": []}],
                "parameters": [
                    {"name": "type", "in": "query", "schema": {"type": "string", "enum": ["form20", "rc", "hsrp"]},
                     "description": "Accept only this document. Without it all three are accepted."},
                    {"name": "save", "in": "query", "schema": {"type": "string", "enum": ["0", "1"], "default": "1"},
                     "description": "0 = do not keep the result on the server's disk"}],
                "requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
                    "type": "object", "required": ["file"], "properties": {"file": {
                        "type": "array", "items": {"type": "string", "format": "binary"},
                        "description": "One file, or repeat the field for the page photos of ONE document"}}}}}},
                "responses": {"200": {"description": "Document was read", "content": {"application/json": {"schema": ref("Result")}}},
                              **{str(h): failure(h) for h in sorted(codes)}}}},
        },
        "components": {
            "securitySchemes": {"apiKey": {"type": "apiKey", "in": "header", "name": "X-API-Key"}},
            "schemas": {
                "Field": {"type": "object", "properties": {
                    "label": text, "value": {"type": "string", "nullable": True},
                    "confidence": {"type": "number", "nullable": True, "minimum": 0, "maximum": 1, "description": "How sure the reader is of this value"},
                    "needs_check": {"type": "boolean", "description": "true = show this field to a person"},
                    "status": {"type": "string", "description": "RC / HSRP fields only: found, blank or not_in_form20"},
                    "number": {"type": "string", "description": "Item number on Form 20"}, "page_index": {"type": "integer", "nullable": True}}},
                "Result": {"type": "object", "required": ["ok", "document_type", "decision", "confidence", "validation"], "properties": {
                    "ok": {"type": "boolean"}, "document_type": {"type": "string", "enum": ["form20", "rc", "hsrp"]},
                    "decision": {"type": "string", "enum": ["accept", "check"], "description": "accept = nothing is marked; check = a person should look at the marked fields"},
                    "confidence": {"type": "object", "description": "Over the required fields; a missing one counts as 0", "properties": {
                        "score": {"type": "number", "description": "Average, 0 to 1"}, "lowest_score": {"type": "number"}, "lowest_field": text}},
                    "validation": {"type": "object", "properties": {"valid": {"type": "boolean"}, "errors": {"type": "array", "items": {
                        "type": "object", "properties": {"field": text, "message": text}}}}},
                    "quality": {"type": "string", "enum": ["complete", "partial", "review_needed"]},
                    "flags": {"type": "array", "items": text}, "notes": {"type": "array", "items": text},
                    "rc_details": group({k: label for k, label, _ in RC_LAYOUT} | _EXTRA),
                    "form20_fields": group({i.key: f"{i.number} {i.label}" for i in FORM_ITEMS}),
                    "hsrp_details": group(_HSRP_TITLES),
                    "file_name": text, "model": text, "page_count": {"type": "integer"}, "time_s": {"type": "number"},
                    "result_id": text, "processed_at": text}},
                "Error": {"type": "object", "required": ["ok", "error", "error_code"], "properties": {
                    "ok": {"type": "boolean", "enum": [False]}, "error": {"type": "string", "description": "Message to show to the user"},
                    "error_code": {"type": "string", "enum": list(ERRORS)}, "decision": {"type": "string", "enum": ["reject"]}}},
            },
        },
    }
