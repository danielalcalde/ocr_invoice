from __future__ import annotations

import argparse
import json
from typing import Any, Dict
import time

from flask import Flask, Response, request

from ocr_invoice.config import get_default_config
from ocr_invoice.pipeline import build_epc_qr_png, normalize_amount_de, validate_and_format_iban

app = Flask(__name__)

TOKEN_STATE: Dict[str, Dict[str, Any]] = {}
APP_CONFIG = get_default_config()


def _stringify_keys(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {str(key): value for key, value in payload.items()}


@app.route("/submit", methods=["GET", "POST"])
def handle_submit():
    if request.method == "GET":
        return {
            "message": "Submit form data via POST.",
        }, 200

    if request.form:
        submitted = request.form.to_dict(flat=False)
        printable = json.dumps(_stringify_keys(submitted), ensure_ascii=False, indent=2)
        token = submitted.get("regenerate_token", [request.args.get("token", "unknown")])[0]
        single_values = {k: (v[-1] if isinstance(v, list) else v) for k, v in submitted.items()}
        internal = APP_CONFIG.map_form_fields(single_values)
        TOKEN_STATE[token] = {
            "payload": submitted,
            "internal": internal,
            "count": TOKEN_STATE.get(token, {}).get("count", 0) + 1,
        }
        print(f"Received submission (token={token}):\n{printable}", flush=True)
    else:
        raw_bytes = request.get_data() or b""
        print(
            f"Received raw payload ({request.content_type or 'unknown'}), size={len(raw_bytes)} bytes",
            flush=True,
        )
    
    # Respond with a simple FDF indicating success
    fdf = (
        "%FDF-1.2\n"
        "1 0 obj << /FDF << /Status (Form submitted successfully) >> >> endobj\n"
        "trailer\n"
        "<< /Root 1 0 R >>\n"
        "%%EOF\n"
    )
    return Response(fdf, 
                    status=200,
                    mimetype='application/vnd.fdf')


@app.route("/tokens", methods=["GET"])
def list_tokens():
    return TOKEN_STATE, 200


@app.route("/redirect", methods=["GET"])
def handle_redirect():
    token = request.args.get("token", "unknown")
    time.sleep(0.1) # slight delay to allow for the pdf submission to be processed
    info = TOKEN_STATE.get(token)
    if not info:
        time.sleep(0.5)
        info = TOKEN_STATE.get(token)
        if not info:
            return {"error": "unknown token"}, 404
    internal = info.get("internal") or {}
    recipient = (internal.get("recipient") or "").strip()
    iban_raw = internal.get("IBAN")
    iban_fmt, iban_compact, iban_ok = validate_and_format_iban(iban_raw)
    qr_iban = iban_compact if iban_ok else (iban_raw or "")
    amount_norm, amount_float = normalize_amount_de(internal.get("amount"))
    reference = (internal.get("reference") or "").strip()
    qr_bytes = build_epc_qr_png(recipient, qr_iban, amount_float, reference)
    print(f"Redirect called for token={token}; returning QR.", flush=True)
    return Response(qr_bytes, mimetype="image/png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple endpoint for PDF form submissions")
    parser.add_argument("--host", default="0.0.0.0", help="Interface to bind (e.g., 192.168.2.110)")
    parser.add_argument("--port", type=int, default=8745, help="Port to bind (default: 8745)")
    args = parser.parse_args()
    app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
