from io import BytesIO
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest
from dotenv import load_dotenv
from PIL import Image
from pypdf import PdfReader
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from ocr_invoice import pipeline, storage_handlers
from ocr_invoice.storage_handlers import DropboxStorageHandler


def _scan_pdf(width=1200, height=1200):
    image = Image.frombytes("RGB", (width, height), Random(42).randbytes(width * height * 3))
    output = BytesIO()
    pdf = canvas.Canvas(output)
    pdf.setTitle("Invoice compression regression")
    for index in range(2):
        pdf.drawImage(ImageReader(image), 40, 100, width=500, height=500)
        pdf.drawString(40, 750, "Invoice 123 - Total EUR 42.15")
        if index == 0:
            pdf.acroForm.textfield(name="reference", value="Invoice 123", x=40, y=650)
        pdf.showPage()
    pdf.save()
    return output.getvalue()


def test_scan_compression_and_dropbox_replacement(monkeypatch):
    source = _scan_pdf()
    assert len(source) > 2_000_000
    monkeypatch.delenv("MAX_PDF_SIZE", raising=False)
    uploads = []
    moves = []
    client = SimpleNamespace(
        files_download=lambda path: (None, SimpleNamespace(content=source)),
        files_upload=lambda data, path, **kwargs: uploads.append((data, path, kwargs)),
        files_move_v2=lambda *args, **kwargs: moves.append(args),
    )
    monkeypatch.setattr(storage_handlers, "dropbox", SimpleNamespace(
        files=SimpleNamespace(WriteMode=lambda mode: mode),
    ))

    def extract(**kwargs):
        prepared = kwargs["original_bytes"]
        assert prepared == uploads[0][0]
        assert len(prepared) <= 2_000_000
        reader = PdfReader(BytesIO(prepared))
        assert len(reader.pages) == 2
        assert reader.metadata.title == "Invoice compression regression"
        assert reader.get_fields()["reference"]["/V"] == "Invoice 123"
        for page in reader.pages:
            assert "Invoice 123 - Total EUR 42.15" in page.extract_text()
            assert page.images[0].image.size == (1200, 1200)
        return SimpleNamespace(
            artifact_base="invoice",
            qr_pdf_bytes=None,
            pages_md="",
            context=SimpleNamespace(
                is_prescription=False, iban_ok=True, extracted_display={},
            ),
        )

    monkeypatch.setattr(pipeline, "process_invoice_bytes", extract)
    pipeline._process_with_handler(
        DropboxStorageHandler("/invoices/scan.pdf", client),
        extraction_model=None, verbose=False, debug=False, config=None, emit_result=False,
    )
    assert len(uploads) == 1
    assert uploads[0][1:] == ("/invoices/scan.pdf", {"mode": "overwrite", "mute": True})
    assert moves == [("/invoices/scan.pdf", "/invoices/invoice_bill.pdf")]


def test_large_scan_images_are_resized():
    prepared = pipeline.ensure_pdf_size_limit(
        _scan_pdf(width=2600), filename="wide.pdf", max_bytes=2_000_000,
    )
    assert len(prepared) <= 2_000_000
    reader = PdfReader(BytesIO(prepared))
    assert reader.pages[0].images[0].image.width == 2400
    assert reader.get_fields()["reference"]["/V"] == "Invoice 123"


def test_explicit_limit_overrides_environment(monkeypatch):
    monkeypatch.setenv("MAX_PDF_SIZE", "1")
    source = b"unchanged"
    assert pipeline.ensure_pdf_size_limit(source, filename="scan.pdf", max_bytes=100) is source


def test_env_file_limit_is_resolved_after_pipeline_import(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MAX_PDF_SIZE", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("MAX_PDF_SIZE=100\n")
    load_dotenv(env_file)
    monkeypatch.setattr(pipeline, "_compress_pdf_stream", lambda *args: b"small")
    assert pipeline.ensure_pdf_size_limit(b"x" * 101, filename="scan.pdf") == b"small"


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_disabled_limit_leaves_source_untouched(monkeypatch, limit):
    monkeypatch.setenv("MAX_PDF_SIZE", limit)
    source = b"x" * 2_000_001
    assert pipeline.ensure_pdf_size_limit(source, filename="scan.pdf") is source


def test_unreachable_limit_does_not_replace_dropbox_source(monkeypatch):
    monkeypatch.setenv("MAX_PDF_SIZE", "1")
    uploads = []
    client = SimpleNamespace(
        files_download=lambda path: (None, SimpleNamespace(content=_scan_pdf())),
        files_upload=lambda *args, **kwargs: uploads.append(args),
    )
    handler = DropboxStorageHandler("/invoices/scan.pdf", client)
    monkeypatch.setattr(handler, "handle_failure", lambda exc: None)
    with pytest.raises(ValueError, match="even after compression"):
        pipeline._process_with_handler(
            handler, extraction_model=None, verbose=False, debug=False,
            config=None, emit_result=False,
        )
    assert uploads == []
