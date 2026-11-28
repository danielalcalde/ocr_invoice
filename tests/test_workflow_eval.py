from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import os

import pytest

from ocr_invoice import workflow_eval
from ocr_invoice.workflow_eval import ComparisonResult


class DummyReader:
    def __init__(self, metadata: dict, fields: dict):
        self.metadata = metadata
        self._fields = fields

    def get_fields(self):
        return self._fields


def test_compare_pdf_values_normalizes_entries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    extracted = {
        "IBAN": "DE00111122223333444455",
        "amount": "1.234,50",
        "invoice_date": "2024-01-15",
        "reference": " RECHNUNG   42 ",
    }
    reader = DummyReader(
        metadata={"/OCRMarkdown": "Mock Markdown"},
        fields={
            "field_0": {"/TU": "IBAN", "/V": "DE00 1111 2222 3333 4444 55"},
            "field_1": {"/TU": "Betrag", "/V": "1.234,50 €"},
            "field_2": {"/TU": "Datum der Rechnung", "/V": "2024-01-15"},
            "field_3": {"/TU": "Verwendungszweck", "/V": "Rechnung 42"},
        },
    )
    monkeypatch.setattr(workflow_eval, "_load_reader", lambda _: reader)
    original_path = tmp_path / "original.pdf"
    monkeypatch.setattr(workflow_eval, "_find_original_invoice", lambda _: original_path)

    captured = {}

    def fake_regenerate(original, **kwargs):
        captured["original"] = original
        captured["kwargs"] = kwargs
        return SimpleNamespace(
            extracted_internal_norm=extracted,
            extracted_display=extracted,
        )

    monkeypatch.setattr(workflow_eval, "_build_regenerated_context", fake_regenerate)
    comparisons, error = workflow_eval.compare_pdf_values(tmp_path / "sample_qr.pdf")
    assert error is None
    assert captured["original"] == original_path
    assert len(comparisons) == 4
    results = {entry.field: entry for entry in comparisons}
    assert results["IBAN"].matches
    assert results["amount"].matches
    assert results["reference"].matches
    assert results["invoice_date"].matches
    assert results["amount"].normalized_form_value == "1234.50"


def test_evaluate_directory_produces_report(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    pdf_dir = tmp_path / "cases"
    pdf_dir.mkdir()
    pdf_file = pdf_dir / "case_qr.pdf"
    pdf_file.write_bytes(b"%PDF-FAKE")

    def fake_compare(
        path: Path,
        *,
        config=None,
        extraction_model=None,
    ) -> Tuple[List[ComparisonResult], None]:
        assert path == pdf_file
        assert config is not None
        assert extraction_model is not None
        return (
            [
                ComparisonResult(
                    pdf_path=path,
                    field="IBAN",
                    form_value="DE00 1234",
                    generated_value="DE001234",
                    normalized_form_value="DE001234",
                    normalized_generated_value="DE001234",
                    evaluated=True,
                ),
                ComparisonResult(
                    pdf_path=path,
                    field="amount",
                    form_value="12,34 €",
                    generated_value="12.35",
                    normalized_form_value="12.34",
                    normalized_generated_value="12.35",
                    evaluated=True,
                ),
                ComparisonResult(
                    pdf_path=path,
                    field="invoice_date",
                    form_value="",
                    generated_value="2024-02-01",
                    normalized_form_value="",
                    normalized_generated_value="2024-02-01",
                    evaluated=False,
                ),
                ComparisonResult(
                    pdf_path=path,
                    field="reference",
                    form_value="ABC",
                    generated_value="XYZ",
                    normalized_form_value="ABC",
                    normalized_generated_value="XYZ",
                    evaluated=True,
                ),
            ],
            None,
        )

    monkeypatch.setattr(workflow_eval, "compare_pdf_values", fake_compare)
    report_file = tmp_path / "report.jsonl"
    summary, overall, doc_stats, per_file_errors = workflow_eval.evaluate_directory(
        pdf_dir,
        report_path=report_file,
        recursive=False,
    )
    assert report_file.exists()
    lines = report_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert summary["IBAN"]["correct"] == 1
    assert summary["IBAN"]["evaluated"] == 1
    assert summary["amount"]["correct"] == 0
    assert summary["amount"]["evaluated"] == 1
    assert summary["invoice_date"]["evaluated"] == 0
    assert overall["evaluated"] == 3
    assert overall["correct"] == 1
    assert doc_stats["documents"] == 1
    assert doc_stats["perfect"] == 0
    assert per_file_errors[str(pdf_file)] == [
        {"field": "amount", "form_value": "12,34 €", "generated_value": "12.35"},
        {"field": "reference", "form_value": "ABC", "generated_value": "XYZ"},
    ]


def test_evaluate_directory_verbose_prints_progress(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_dir = tmp_path / "cases"
    pdf_dir.mkdir()
    pdf_file = pdf_dir / "case_qr.pdf"
    pdf_file.write_bytes(b"%PDF-FAKE")

    def fake_compare(
        path: Path,
        *,
        config=None,
        extraction_model=None,
    ) -> Tuple[List[ComparisonResult], None]:
        assert path == pdf_file
        assert extraction_model is not None
        return (
            [
                ComparisonResult(
                    pdf_path=path,
                    field="IBAN",
                    form_value="",
                    generated_value="",
                    normalized_form_value="",
                    normalized_generated_value="",
                    evaluated=False,
                )
            ],
            None,
        )

    monkeypatch.setattr(workflow_eval, "compare_pdf_values", fake_compare)
    workflow_eval.evaluate_directory(
        pdf_dir,
        report_path=pdf_dir / "report.jsonl",
        verbose=True,
    )
    output = capsys.readouterr().out
    assert "[1/1] Evaluating" in output


@pytest.mark.parametrize("existing_key", [None, "existing-test-key"])
def test_main_honors_custom_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, existing_key) -> None:
    input_dir = tmp_path / "cases"
    input_dir.mkdir()
    report_path = tmp_path / "custom_report.jsonl"
    config_path = tmp_path / "custom_config.yaml"
    config_path.write_text("dummy", encoding="utf-8")
    env_path = tmp_path / "credentials.env"
    env_path.write_text("OPENROUTER_API_KEY=file-test-key\n", encoding="utf-8")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    if existing_key:
        monkeypatch.setenv("OPENROUTER_API_KEY", existing_key)

    sentinel_config = object()
    sentinel_model = object()
    recorded = {}

    def fake_load_config(path: str):
        recorded["config_path"] = path
        return sentinel_config

    def fake_resolve(args):
        assert os.environ["OPENROUTER_API_KEY"] == (existing_key or "file-test-key")
        recorded["resolve_called"] = True
        return sentinel_model

    def fake_evaluate_directory(
        folder: Path,
        *,
        report_path: Path,
        pattern: str,
        recursive: bool,
        verbose: bool,
        extraction_model,
        config,
    ):
        recorded["folder"] = folder
        recorded["report_path"] = report_path
        recorded["pattern"] = pattern
        recorded["recursive"] = recursive
        recorded["verbose"] = verbose
        assert extraction_model is sentinel_model
        assert config is sentinel_config
        summary = {field: {"evaluated": 0, "correct": 0} for field in workflow_eval.EVALUATION_FIELDS}
        overall = {"evaluated": 0, "correct": 0}
        doc_stats = {"documents": 0, "perfect": 0}
        return summary, overall, doc_stats, {}

    monkeypatch.setattr(workflow_eval, "load_config", fake_load_config)
    monkeypatch.setattr(workflow_eval, "resolve_extraction_model_from_args", fake_resolve)
    monkeypatch.setattr(workflow_eval, "evaluate_directory", fake_evaluate_directory)

    exit_code = workflow_eval.main(
        [
            "--input-dir",
            str(input_dir),
            "--report",
            str(report_path),
            "--config",
            str(config_path),
            "--env-file",
            str(env_path),
        ]
    )

    assert exit_code == 0
    assert recorded["config_path"] == str(config_path)
    assert recorded["folder"] == input_dir
    assert recorded["report_path"] == report_path


def test_main_rejects_missing_env_file(tmp_path: Path):
    with pytest.raises(SystemExit) as exc:
        workflow_eval.main(["--input-dir", str(tmp_path), "--env-file", str(tmp_path / "missing.env")])
    assert exc.value.code == 2
