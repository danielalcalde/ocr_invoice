from __future__ import annotations

import json
from pathlib import Path

import pytest

from ocr_invoice import pipeline as pipeline_module


class _FakeOCR:
    def ocr_markdown_pages(self, file_bytes: bytes, filename: str):
        return {"pages": [{"markdown": "sample page"}]}


def test_run_local_artifacts_follow_autorename(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    input_file = tmp_path / "input.pdf"
    input_file.write_bytes(b"original")

    output_dir = tmp_path / "out"
    output_dir.mkdir()

    expected_base = "01.01.24_visit_50.00"
    existing_stem = f"{expected_base}_bill"
    (output_dir / f"{existing_stem}.pdf").write_bytes(b"existing")

    monkeypatch.setattr(pipeline_module, "make_ocr", lambda *args, **kwargs: _FakeOCR())

    extracted = {
        "recipient": "Clinic",
        "IBAN": "DE44 5001 0517 5407 3249 31",
        "amount": "50,00",
        "invoice_date": "2024-01-01",
        "reference": "visit",
        "reason": "VISIT",
        "is_prescription": False,
    }
    monkeypatch.setattr(
        pipeline_module,
        "extract_fields_with_litellm",
        lambda *args, **kwargs: dict(extracted),
    )
    monkeypatch.setattr(pipeline_module, "build_epc_qr_png", lambda *args, **kwargs: b"qr-bytes")
    monkeypatch.setattr(
        pipeline_module,
        "create_editable_invoice_pdf",
        lambda **kwargs: b"pdf-content",
    )
    monkeypatch.setattr(
        pipeline_module,
        "embed_ocr_metadata",
        lambda pdf_bytes, *args, **kwargs: pdf_bytes,
    )

    pipeline_module.process_storage_invoice(
        input_file,
        backend=pipeline_module.build_local_backend(output_dir=str(output_dir)),
    )

    captured = capsys.readouterr().out.strip()
    result = json.loads(captured)
    moved_path = Path(result["moved_original_to"])
    assert moved_path.name.endswith(".pdf")
    assert moved_path.stem != existing_stem
    assert moved_path.stem.startswith(existing_stem)
    assert "_bill" in moved_path.stem
    assert moved_path.exists()

    final_stem = moved_path.stem
    uploaded_pdf = Path(result["uploaded_pdf_to"])
    assert uploaded_pdf.name == f"{final_stem}_qr.pdf"
    assert uploaded_pdf.exists()
    assert result["extracted"]["reason"] == "visit"


def test_process_storage_invoice_marks_unknown_on_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    input_file = tmp_path / "input.pdf"
    input_file.write_bytes(b"original")

    output_dir = tmp_path / "out"
    output_dir.mkdir()

    class Boom(Exception):
        pass

    def raise_boom(*args, **kwargs):
        raise Boom("fail")

    monkeypatch.setattr(pipeline_module, "process_invoice_bytes", raise_boom)

    with pytest.raises(Boom):
        pipeline_module.process_storage_invoice(
            input_file,
            backend=pipeline_module.build_local_backend(output_dir=str(output_dir)),
        )

    renamed = input_file.with_name("input_unknown.pdf")
    assert renamed.exists()
    log_file = input_file.with_name("input_unknown.log")
    assert log_file.exists()
    assert "Boom" in log_file.read_text()
