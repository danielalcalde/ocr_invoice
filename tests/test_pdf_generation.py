from __future__ import annotations

from io import BytesIO

import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject

from ocr_invoice import pdf_generation
from ocr_invoice.pdf_generation import create_editable_invoice_pdf, embed_ocr_metadata


def _make_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_create_editable_invoice_pdf_prefers_spire(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(pdf_generation, "_SPIRE_AVAILABLE", True)
    monkeypatch.setattr(pdf_generation, "_REPORTLAB_AVAILABLE", True)

    def fake_spire(table_data, qr_bytes, warning, token):
        assert table_data == {"A": 1}
        assert qr_bytes == b"qr"
        assert warning == "warn"
        assert token is None
        return b"spire-bytes", None

    monkeypatch.setattr(pdf_generation, "_create_pdf_with_spire", fake_spire)
    monkeypatch.setattr(pdf_generation, "_create_pdf_with_reportlab", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("should not call reportlab")))

    result = create_editable_invoice_pdf({"A": 1}, b"qr", "warn")
    assert result == b"spire-bytes"


def test_create_editable_invoice_pdf_falls_back_to_reportlab(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(pdf_generation, "_SPIRE_AVAILABLE", False)
    monkeypatch.setattr(pdf_generation, "_REPORTLAB_AVAILABLE", True)

    def fake_reportlab(table_data, qr_bytes, warning, token):
        return b"reportlab-bytes", None

    monkeypatch.setattr(pdf_generation, "_create_pdf_with_reportlab", fake_reportlab)

    result = create_editable_invoice_pdf({"B": 2}, None, None)
    assert result == b"reportlab-bytes"


def test_create_editable_invoice_pdf_requires_pdf_backend(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(pdf_generation, "_SPIRE_AVAILABLE", False)
    monkeypatch.setattr(pdf_generation, "_REPORTLAB_AVAILABLE", False)

    with pytest.raises(RuntimeError):
        create_editable_invoice_pdf({}, None, None)


def test_embed_ocr_metadata_adds_entries():
    original = _make_pdf_bytes()
    augmented = embed_ocr_metadata(
        original,
        "markdown text",
        {"Example": 123, "/AlreadyFormatted": "yes", "NoneValue": None},
    )
    reader = PdfReader(BytesIO(augmented))
    metadata = reader.metadata
    assert metadata["/OCRMarkdown"] == "markdown text"
    assert metadata["/Example"] == "123"
    assert metadata["/AlreadyFormatted"] == "yes"
    assert "/NoneValue" not in metadata


def test_embed_ocr_metadata_no_changes_returns_original():
    original = _make_pdf_bytes()
    same = embed_ocr_metadata(original, "", None)
    assert same is original


def test_append_submit_button_sets_submit_action():
    original = _make_pdf_bytes()
    augmented = pdf_generation._append_submit_button(  # pylint: disable=protected-access
        original,
        submit_url="https://example.com/submit",
        redirect_url=None,
        button_rect=(10.0, 10.0, 120.0, 36.0),
        form_token=None,
    )
    reader = PdfReader(BytesIO(augmented))
    page = reader.pages[0]
    button_annots = [
        annot.get_object()
        for annot in page.get("/Annots", [])
        if annot.get_object().get("/FT") == "/Btn"
    ]
    assert button_annots, "Button widget missing"
    button = button_annots[-1]
    assert button.get(NameObject("/Rect")) is not None
    action = button.get(NameObject("/A"))
    assert action is not None
    assert action.get(NameObject("/S")) == NameObject("/SubmitForm")
    file_spec = action.get(NameObject("/F"))
    assert file_spec.get(NameObject("/F")) == "https://example.com/submit"


def test_append_submit_button_redirect_only_uses_link():
    original = _make_pdf_bytes()
    augmented = pdf_generation._append_submit_button(  # pylint: disable=protected-access
        original,
        submit_url=None,
        redirect_url="https://example.com/redirect",
        button_rect=(10.0, 10.0, 120.0, 36.0),
        form_token="abc",
    )
    reader = PdfReader(BytesIO(augmented))
    page = reader.pages[0]
    link_annots = [
        annot.get_object()
        for annot in page.get("/Annots", [])
        if annot.get_object().get("/Subtype") == "/Link"
    ]
    assert link_annots, "Link annotation missing"
    link = link_annots[-1]
    action = link.get(NameObject("/A"))
    assert action.get(NameObject("/URI")) == "https://example.com/redirect?token=abc"
