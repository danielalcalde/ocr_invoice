from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace

import pytest

from ocr_invoice import pipeline as pipeline_module
from ocr_invoice.pipeline import (
    _autorename_local,
    build_epc_qr_png,
    build_extraction_context,
    build_new_name,
    coerce_bool,
    ensure_pdf_size_limit,
    normalize_amount_de,
    _derive_prescription_flags,
    sanitize_filename,
    sanitize_metadata_key,
    validate_and_format_iban,
)
from ocr_invoice.storage_handlers import StorageResult


def _build_sample_pdf_bytes(pages: int = 3) -> bytes:
    from io import BytesIO
    from reportlab.pdfgen import canvas

    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=(612, 792))
    text = "Sample text " * 25
    for _ in range(pages):
        for line in range(80):
            c.drawString(40, 780 - line * 8, text)
        c.showPage()
    c.save()
    return buf.getvalue()


def _fake_artifacts() -> SimpleNamespace:
    context = SimpleNamespace(
        iban_ok=True,
        is_prescription=False,
        extracted_display={},
    )
    return SimpleNamespace(
        artifact_base="artifact",
        qr_pdf_bytes=None,
        pages_md="",
        context=context,
    )


def test_build_epc_qr_png_produces_png_bytes():
    png_bytes = build_epc_qr_png(
        recipient="Test Empfänger",
        iban="DE44500105175407324931",
        amount_number=42.15,
        reference="Invoice 123",
    )
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 100


def test_build_epc_qr_png_allows_missing_amount(monkeypatch: pytest.MonkeyPatch):
    captured_kwargs = {}

    class FakeQR:
        def save(self, buf, kind, scale):
            buf.write(b"\x89PNG\r\n\x1a\nstub")

    def fake_make_epc_qr(**kwargs):
        captured_kwargs.update(kwargs)
        return FakeQR()

    monkeypatch.setattr(pipeline_module.segno_helpers, "make_epc_qr", fake_make_epc_qr)
    png_bytes = build_epc_qr_png(
        recipient="Someone",
        iban="DE44500105175407324931",
        amount_number=None,
        reference="REF",
    )
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert captured_kwargs["amount"] == pipeline_module.EPC_MIN_AMOUNT


def test_build_epc_qr_png_ignores_zero_amount(monkeypatch: pytest.MonkeyPatch):
    captured_kwargs = {}

    class FakeQR:
        def save(self, buf, kind, scale):
            buf.write(b"\x89PNG\r\n\x1a\nzero")

    def fake_make_epc_qr(**kwargs):
        captured_kwargs.update(kwargs)
        return FakeQR()

    monkeypatch.setattr(pipeline_module.segno_helpers, "make_epc_qr", fake_make_epc_qr)
    png_bytes = build_epc_qr_png(
        recipient="Zero",
        iban="DE44500105175407324931",
        amount_number=0,
        reference="REF",
    )
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert captured_kwargs["amount"] == pipeline_module.EPC_MIN_AMOUNT


def test_build_epc_qr_png_truncates_overlong_iban():
    long_iban = "D" * 40  # exceeds EPC max length (34)
    png_bytes = build_epc_qr_png(
        recipient="Clinic",
        iban=long_iban,
        amount_number=10.0,
        reference="Invoice",
    )
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")


def test_build_epc_qr_png_truncates_overlong_recipient(monkeypatch: pytest.MonkeyPatch):
    captured = {}

    class FakeQR:
        def save(self, buf, kind, scale):
            buf.write(b"\x89PNG\r\n\x1a\nrecipient")

    def fake_make_epc_qr(**kwargs):
        captured.update(kwargs)
        return FakeQR()

    monkeypatch.setattr(pipeline_module.segno_helpers, "make_epc_qr", fake_make_epc_qr)
    long_name = "Gemeinschaftspraxis " + ("X" * 100)
    png_bytes = build_epc_qr_png(
        recipient=long_name,
        iban="DE44500105175407324931",
        amount_number=10.0,
        reference="Invoice",
    )
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(captured["name"]) == pipeline_module.EPC_MAX_NAME_LENGTH
    assert captured["name"].startswith("Gemeinschaftspraxis ")


@pytest.mark.parametrize(
    "value,expected",
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        (" yes ", True),
        ("NEIN", False),
        (None, None),
        ("maybe", None),
    ],
)
def test_coerce_bool(value, expected):
    assert coerce_bool(value) == expected


@pytest.mark.parametrize(
    "raw,expected_text,expected_value",
    [
        ("123,45", "123.45", 123.45),
        ("1.235,45", "1235.45", 1235.45),
        ("€ 50,7", "50.70", 50.7),
        ("1,234.50", "1234.50", 1234.5),
        ("1,234,567.89", "1234567.89", 1234567.89),
        ("1,234", "1234.00", 1234.0),
        ("1,234,567", "1234567.00", 1234567.0),
        ("", "", None),
        ("abc", "", None),
    ],
)
def test_normalize_amount_de(raw, expected_text, expected_value):
    text, value = normalize_amount_de(raw)
    assert text == expected_text
    assert value == expected_value


def test_validate_and_format_iban_success():
    formatted, compact, ok = validate_and_format_iban(" de44 5001 0517 5407 3249 31 ")
    assert formatted == "DE44 5001 0517 5407 3249 31"
    assert compact == "DE44500105175407324931"
    assert ok is True


def test_validate_and_format_iban_failure():
    formatted, compact, ok = validate_and_format_iban("DE12")
    assert formatted == "DE12"
    assert compact == ""
    assert ok is False


@pytest.mark.parametrize(
    "name,expected",
    [
        ("  simple.pdf  ", "simple.pdf"),
        ("invoice:/\\..name", "invoice-.name"),
        ("\nweird\tname\r", "weirdname"),
    ],
)
def test_sanitize_filename(name, expected):
    assert sanitize_filename(name) == expected


@pytest.mark.parametrize(
    "key,expected",
    [
        ("Zahlungsempfänger", "Extracted_Zahlungsempf_nger"),
        ("  ", "Extracted_Field"),
        ("Ist_Rezept", "Extracted_Ist_Rezept"),
    ],
)
def test_sanitize_metadata_key(key, expected):
    assert sanitize_metadata_key(key) == expected


def test_build_new_name_combines_fields():
    extracted = {
        "Datum der Rechnung": "2024-01-31",
        "Grund": "Routine Check",
    }
    cfg = pipeline_module.get_default_config()
    internal = cfg.to_internal(extracted)
    new_name = build_new_name(internal, "50.00")
    assert new_name == "31.01.24_routine_check_50.00"
    assert sanitize_filename(new_name) == "31.01.24_routine_check_50.00"


def test_prescription_flag_respects_explicit_false():
    internal_norm = {"IBAN": ""}
    internal_raw = {"is_prescription": False}
    flags = _derive_prescription_flags(
        internal_norm,
        internal_raw,
        iban_ok=False,
        original_iban_value=None,
    )
    assert flags["is_prescription"] is False
    assert internal_norm["_is_prescription"] is False
    assert flags["llm_prescription"] is False


def test_autorename_local_handles_collisions(tmp_path: Path):
    source = tmp_path / "source.pdf"
    source.write_bytes(b"origin")
    target = tmp_path / "target.pdf"

    result = _autorename_local(source, target)
    assert result == target.resolve()
    assert target.read_bytes() == b"origin"

    second_source = tmp_path / "second.pdf"
    second_source.write_bytes(b"second")
    result_two = _autorename_local(second_source, target)
    assert result_two.name == "target_1.pdf"
    assert result_two.read_bytes() == b"second"


def test_autorename_local_noop_when_same_file(tmp_path: Path):
    target = tmp_path / "target.pdf"
    target.write_bytes(b"content")
    result = _autorename_local(target, target)
    assert result == target.resolve()
    assert target.read_bytes() == b"content"


def test_list_local_pdf_candidates_handles_uppercase(tmp_path: Path):
    upper = tmp_path / "INVOICE.PDF"
    upper.write_bytes(b"pdfcontent")
    lower = tmp_path / "invoice.pdf"
    lower.write_bytes(b"pdfcontent2")
    # Add an already processed sibling to ensure it is skipped.
    processed = tmp_path / "invoice_qr.PDF"
    processed.write_bytes(b"processed")

    candidates, skipped = pipeline_module.list_local_pdf_candidates(tmp_path, recursive=False)
    candidate_names = {p.name for p in candidates}
    # Both raw variants should be skipped because a processed sibling exists.
    assert upper.name not in candidate_names
    assert lower.name not in candidate_names
    # processed sibling should always be skipped
    assert processed.name not in candidate_names
    assert skipped == 3


def test_build_extraction_context_normalizes_invoice_date():
    context = build_extraction_context(
        filename="sample.pdf",
        pages_md="",
        extracted={
            "Zahlungsempfänger": "Clinic",
            "IBAN": "DE44 5001 0517 5407 3249 31",
            "Betrag": "50,00",
            "Datum der Rechnung": "11.03.25",
            "Verwendungszweck": "visit",
            "Grund": "Check",
            "Ist Rezept": False,
        },
    )
    assert context.extracted_internal_norm["invoice_date"] == "11.03.2025"
    assert context.extracted_display["Datum der Rechnung"] == "11.03.2025"


@pytest.mark.parametrize("date_key", ["invoice_date", "date", "Datum", "Rezeptdatum", "Ausstellungsdatum"])
def test_prescription_filename_includes_issue_date(date_key):
    context = build_extraction_context(
        filename="prescription.pdf",
        pages_md="",
        extracted={
            date_key: "11.03.2025",
            "amount": "0.00",
            "reason": "Physiotherapie",
            "is_prescription": True,
        },
    )
    assert context.extracted_internal_norm["invoice_date"] == "11.03.2025"
    assert pipeline_module._build_artifact_base(context) == "11.03.25_physiotherapie_0.00_prescription"


def test_compress_pdf_stream_shrinks_redundant_text():
    pdf_bytes = _build_sample_pdf_bytes(pages=4)
    compressed = pipeline_module._compress_pdf_stream(pdf_bytes, "sample.pdf")
    assert len(compressed) <= len(pdf_bytes)


def test_ensure_pdf_size_limit_returns_original_when_small():
    pdf_bytes = _build_sample_pdf_bytes(pages=1)
    result = ensure_pdf_size_limit(pdf_bytes, filename="small.pdf", max_bytes=len(pdf_bytes) + 100)
    assert result == pdf_bytes


def test_ensure_pdf_size_limit_compresses_when_possible(monkeypatch: pytest.MonkeyPatch):
    pdf_bytes = b"x" * 4000
    limit = len(pdf_bytes) - 500

    def fake_compress(data, filename):
        assert data is pdf_bytes
        return b"c" * (limit - 10)

    monkeypatch.setattr(pipeline_module, "_compress_pdf_stream", fake_compress)
    compressed = ensure_pdf_size_limit(pdf_bytes, filename="large.pdf", max_bytes=limit)
    assert compressed == b"c" * (limit - 10)


def test_ensure_pdf_size_limit_raises_when_still_large(monkeypatch: pytest.MonkeyPatch):
    pdf_bytes = b"y" * 5000
    limit = 1024

    def fake_compress(data, filename):
        return b"z" * (limit + 100)

    monkeypatch.setattr(pipeline_module, "_compress_pdf_stream", fake_compress)
    monkeypatch.setattr(pipeline_module, "compress_pdf_images", lambda data, **kwargs: data)
    with pytest.raises(ValueError):
        ensure_pdf_size_limit(pdf_bytes, filename="huge.pdf", max_bytes=limit)


def test_process_with_handler_replaces_source_when_compressed(monkeypatch: pytest.MonkeyPatch):
    class DummyHandler:
        def __init__(self):
            self.replaced = None

        def read_source(self):
            return b"ORIGINAL", "invoice.pdf"

        def replace_source(self, new_bytes: bytes) -> None:
            self.replaced = new_bytes

        def finalize_success(self, artifacts, *, debug: bool):
            return StorageResult(
                input_path="input.pdf",
                storage="dummy",
                new_original_path="processed.pdf",
                qr_pdf_path=None,
                markdown_path=None,
            )

        def handle_failure(self, exc: Exception) -> None:  # pragma: no cover - not triggered
            raise AssertionError("should not fail")

    handler = DummyHandler()

    def fake_ensure(data, **kwargs):
        assert data == b"ORIGINAL"
        return b"compressed"

    def fake_process(**kwargs):
        assert kwargs["original_bytes"] == b"compressed"
        return _fake_artifacts()

    monkeypatch.setattr(pipeline_module, "ensure_pdf_size_limit", fake_ensure)
    monkeypatch.setattr(pipeline_module, "process_invoice_bytes", fake_process)

    payload = pipeline_module._process_with_handler(
        handler,
        extraction_model=None,
        verbose=False,
        debug=False,
        config=None,
        emit_result=False,
    )

    assert handler.replaced == b"compressed"
    assert payload["storage"] == "dummy"


def test_process_with_handler_keeps_original_when_already_small(monkeypatch: pytest.MonkeyPatch):
    class DummyHandler:
        def __init__(self):
            self.replace_calls = 0

        def read_source(self):
            return b"raw", "invoice.pdf"

        def replace_source(self, new_bytes: bytes) -> None:
            self.replace_calls += 1

        def finalize_success(self, artifacts, *, debug: bool):
            return StorageResult(
                input_path="input.pdf",
                storage="dummy",
                new_original_path="processed.pdf",
                qr_pdf_path=None,
                markdown_path=None,
            )

        def handle_failure(self, exc: Exception) -> None:  # pragma: no cover - not triggered
            raise AssertionError("should not fail")

    handler = DummyHandler()

    def fake_ensure(data, **kwargs):
        return data  # no compression needed

    def fake_process(**kwargs):
        assert kwargs["original_bytes"] == b"raw"
        return _fake_artifacts()

    monkeypatch.setattr(pipeline_module, "ensure_pdf_size_limit", fake_ensure)
    monkeypatch.setattr(pipeline_module, "process_invoice_bytes", fake_process)

    pipeline_module._process_with_handler(
        handler,
        extraction_model=None,
        verbose=False,
        debug=False,
        config=None,
        emit_result=False,
    )

    assert handler.replace_calls == 0
