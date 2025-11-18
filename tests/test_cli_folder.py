from __future__ import annotations

import sys
from pathlib import Path

import pytest

from ocr_invoice import cli, dropbox_utils
from ocr_invoice.pdf_filters import should_process_pdf_path
from ocr_invoice.pipeline import InvoiceJobStatus, JobStream, list_local_pdf_candidates


def test_should_process_pdf_filters_by_suffix(tmp_path: Path) -> None:
    invoice = tmp_path / "invoice.pdf"
    invoice.write_text("x")
    assert should_process_pdf_path(invoice)

    (tmp_path / "invoice_qr.pdf").write_text("x")
    assert not should_process_pdf_path(invoice)
    # Case-insensitive sibling check should also skip when suffix casing differs.
    (tmp_path / "invoice_qr.PDF").write_text("x")
    assert not should_process_pdf_path(invoice)

    prescription = tmp_path / "diagnosis_prescription.pdf"
    prescription.write_text("x")
    assert not should_process_pdf_path(prescription)

    bill = tmp_path / "diagnosis_bill.pdf"
    bill.write_text("x")
    assert not should_process_pdf_path(bill)

    unknown = tmp_path / "diagnosis_unknown.pdf"
    unknown.write_text("x")
    assert not should_process_pdf_path(unknown)

    qr_file = tmp_path / "other_qr.pdf"
    qr_file.write_text("x")
    assert not should_process_pdf_path(qr_file)


def test_list_candidate_pdfs_excludes_processed(tmp_path: Path) -> None:
    ready = tmp_path / "pending.pdf"
    ready.write_text("x")
    processed = tmp_path / "done.pdf"
    processed.write_text("x")
    (tmp_path / "done_qr.pdf").write_text("x")
    (tmp_path / "done_prescription.pdf").write_text("x")

    candidates, skipped = list_local_pdf_candidates(tmp_path, recursive=False)
    assert candidates == [ready]
    assert skipped == 3


def test_process_folder_invokes_general_iterator(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "a.pdf").write_text("x")
    captured = {}

    def fake_iter(folder, *, backend, **kwargs):
        captured["folder"] = folder
        captured["backend"] = backend.name
        iterator = iter([InvoiceJobStatus(path="a.pdf", storage=backend.name, result={})])
        return JobStream(iterator=iterator, total=1, skipped=0)

    monkeypatch.setattr(cli, "iter_storage_folder", fake_iter)
    monkeypatch.setattr(cli, "_drain_job_stream", lambda *args, **kwargs: None)

    cli.process_folder(
        tmp_path,
        recursive=False,
        verbose=False,
        debug=False,
        storage="local",
        output_dir=None,
    )

    assert captured["folder"] == tmp_path
    assert captured["backend"] == "local"


def test_drain_job_stream_reports_failures(capsys: pytest.CaptureFixture[str]) -> None:
    iterator = iter(
        [
            InvoiceJobStatus(path="a.pdf", storage="local", result={}),
            InvoiceJobStatus(path="b.pdf", storage="local", result=None, error=RuntimeError("boom")),
        ]
    )

    job_stream = JobStream(iterator=iterator, total=2, skipped=1)
    processed = cli._drain_job_stream(job_stream, label="PDFs")
    captured = capsys.readouterr()

    assert processed == 1
    assert "[1/2] Processing a.pdf" in captured.out
    assert "[2/2] Processing b.pdf" in captured.out
    assert "Failed to process b.pdf: boom" in captured.err
    assert "Processed 1/2 PDFs (skipped 1)." in captured.out


def test_main_auto_detects_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "pending.pdf").write_text("x")
    captured = {}

    def fake_iter(folder, *, backend, **kwargs):
        captured["folder"] = folder
        iterator = iter([InvoiceJobStatus(path="pending.pdf", storage=backend.name, result={})])
        return JobStream(iterator=iterator, total=1, skipped=0)

    def fake_process_storage(*args, **kwargs):
        raise AssertionError("process_storage_invoice should not be called for directories")

    monkeypatch.setattr(cli, "iter_storage_folder", fake_iter)
    monkeypatch.setattr(cli, "process_storage_invoice", fake_process_storage)
    monkeypatch.setattr(cli, "_drain_job_stream", lambda *args, **kwargs: None)
    monkeypatch.setattr(sys, "argv", ["ocr-invoice", str(tmp_path), "--storage", "local"])

    cli.main()
    assert captured["folder"] == tmp_path


def test_filter_dropbox_candidates_skips_generated_files():
    class DummyEntry:
        def __init__(self, name: str, path: str, *, tag: str = "file"):
            self.name = name
            self.path_lower = path.lower()
            self.path_display = path
            self.tag = tag
            self._is_folder = tag == "folder"

    entries = [
        DummyEntry("keep.pdf", "/folder/keep.pdf"),
        DummyEntry("keep_qr.pdf", "/folder/keep_qr.pdf"),
        DummyEntry("skip_prescription.pdf", "/folder/skip_prescription.pdf"),
        DummyEntry("skip_bill.pdf", "/folder/skip_bill.pdf"),
        DummyEntry("skip_unknown.pdf", "/folder/skip_unknown.pdf"),
        DummyEntry("nested.pdf", "/folder/sub/nested.pdf"),
        DummyEntry("nested_qr.pdf", "/folder/sub/nested_qr.pdf"),
    ]

    candidates, skipped = dropbox_utils.filter_dropbox_candidates(entries)
    assert candidates == []
    assert skipped == 7


def test_list_dropbox_candidates_returns_filtered_entries(monkeypatch: pytest.MonkeyPatch):
    fake_dbx = object()
    captured = {}

    def fake_stream(dbx, folder_path, recursive):
        captured["args"] = (dbx, folder_path, recursive)
        return iter(["entry"])

    def fake_filter(entries):
        assert list(entries) == ["entry"]
        return (["/remote/a.pdf"], 2)

    monkeypatch.setattr(dropbox_utils, "_stream_dropbox_entries", fake_stream)
    monkeypatch.setattr(dropbox_utils, "filter_dropbox_candidates", fake_filter)

    result = dropbox_utils.list_dropbox_candidates(fake_dbx, "/remote", recursive=True)
    assert result == (["/remote/a.pdf"], 2)
    assert captured["args"] == (fake_dbx, "/remote", True)


def test_main_detects_dropbox_folder(monkeypatch: pytest.MonkeyPatch):
    fake_dbx = object()
    monkeypatch.setattr(cli, "make_dropbox_client", lambda: fake_dbx)
    monkeypatch.setattr(cli, "dropbox_path_is_folder", lambda *args, **kwargs: True)

    captured = {}

    def fake_iter(folder, *, backend, **kwargs):
        captured["backend"] = backend.name
        captured["folder"] = folder
        return JobStream(iterator=iter([]), total=0, skipped=0)

    def fake_drain(job_stream, **kwargs):
        captured["job_stream"] = job_stream
        captured["drain"] = kwargs

    monkeypatch.setattr(cli, "iter_storage_folder", fake_iter)
    monkeypatch.setattr(cli, "_drain_job_stream", fake_drain)
    monkeypatch.setattr(
        sys,
        "argv",
        ["ocr-invoice", "/Remote/Folder/", "--storage", "dropbox"],
    )

    cli.main()
    assert captured["folder"] == "/Remote/Folder/"
    assert captured["backend"] == "dropbox"
    assert captured["drain"]["label"] == "Dropbox PDFs"
