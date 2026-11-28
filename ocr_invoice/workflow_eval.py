from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

from dotenv import find_dotenv, load_dotenv

from .cli_shared import add_extraction_model_args, resolve_extraction_model_from_args
from .config import AppConfig, get_default_config, load_config
from .extraction_models import ExtractionModel
from .ocr_llm import ExtractionModel_OCR_LLM
from .pipeline import normalize_amount_de, process_invoice_bytes, validate_and_format_iban

try:  # pragma: no cover - exercised in environments without pypdf
    from pypdf import PdfReader  # type: ignore
except ImportError:  # pragma: no cover
    PdfReader = None  # type: ignore[misc, assignment]


DEFAULT_EVAL_MODEL = "groq/qwen/qwen3-32b"
DEFAULT_OCR_PROVIDER = "mistral"
DEFAULT_MISTRAL_OCR_MODEL = "mistral-ocr-latest"
EVALUATION_FIELDS: Sequence[str] = ("IBAN", "amount", "invoice_date", "reference")


@dataclass
class ComparisonResult:
    pdf_path: Path
    field: str
    form_value: str
    generated_value: str
    normalized_form_value: str
    normalized_generated_value: str
    evaluated: bool

    @property
    def matches(self) -> bool:
        return self.evaluated and self.normalized_form_value == self.normalized_generated_value


def _load_reader(pdf_path: Path) -> PdfReader:
    """Open the PDF with pypdf and return a reader instance."""
    if PdfReader is None:  # pragma: no cover - requires optional dependency
        raise RuntimeError("pypdf is required for the evaluation workflow.")
    return PdfReader(str(pdf_path))


def _stringify_pdf_value(value: object) -> str:
    """Convert PDF scalar objects into plain strings."""
    if value is None:
        return ""
    text = str(value)
    if text.startswith("(") and text.endswith(")"):
        return text[1:-1]
    return text


def _iter_widget_dicts(reader: PdfReader) -> Iterable[MutableMapping[str, object]]:
    """Yield every text widget dictionary present in the reader."""
    fields = reader.get_fields() or {}
    if fields:
        for attributes in fields.values():
            if isinstance(attributes, MutableMapping):
                yield attributes
        return
    for page in reader.pages:
        for annot_ref in page.get("/Annots") or []:
            try:
                annot = annot_ref.get_object()
            except Exception:
                continue
            if isinstance(annot, MutableMapping):
                yield annot


def _extract_form_field_values(reader: PdfReader) -> Dict[str, str]:
    """Return a mapping of field label -> user-supplied value."""
    field_data: Dict[str, str] = {}
    for attributes in _iter_widget_dicts(reader):
        subtype = attributes.get("/Subtype")
        if subtype and subtype != "/Widget":
            continue
        field_type = attributes.get("/FT")
        if field_type and field_type not in ("/Tx", "Tx"):
            continue
        raw_label = attributes.get("/TU") or attributes.get("TU") or attributes.get("/T")
        label = _stringify_pdf_value(raw_label).strip().rstrip(":")
        if not label:
            continue
        raw_value = attributes.get("/V") or attributes.get("V") or attributes.get("/DV")
        field_data[label] = _stringify_pdf_value(raw_value).strip()
    return field_data


def _resolve_case_insensitive(path: Path) -> Optional[Path]:
    if path.exists():
        return path
    target_stem = path.stem.casefold()
    target_suffix = path.suffix.casefold()
    parent = path.parent
    try:
        for child in parent.iterdir():
            if not child.is_file():
                continue
            if child.suffix.casefold() != target_suffix:
                continue
            if child.stem.casefold() == target_stem:
                return child
    except FileNotFoundError:
        return None
    return None


def _find_original_invoice(pdf_path: Path) -> Optional[Path]:
    """Best-effort attempt to locate the original invoice corresponding to a *_qr.pdf."""
    stem = pdf_path.stem
    lower_stem = stem.casefold()
    if lower_stem.endswith("_qr"):
        base_stem = stem[: -3]
    else:
        base_stem = stem
    suffix = pdf_path.suffix
    candidates = [
        pdf_path.with_name(f"{base_stem}{suffix}"),
    ]
    lowered_base = base_stem.casefold()
    if not lowered_base.endswith("_bill"):
        candidates.append(pdf_path.with_name(f"{base_stem}_bill{suffix}"))
    if not lowered_base.endswith("_prescription"):
        candidates.append(pdf_path.with_name(f"{base_stem}_prescription{suffix}"))
    for candidate in candidates:
        resolved = _resolve_case_insensitive(candidate)
        if resolved:
            return resolved
    return None


def _build_regenerated_context(
    original_path: Path,
    *,
    extraction_model: Optional[ExtractionModel],
    config: AppConfig,
):
    try:
        original_bytes = original_path.read_bytes()
    except Exception as exc:
        raise RuntimeError(f"Unable to read original invoice '{original_path}': {exc}") from exc
    artifacts = process_invoice_bytes(
        original_bytes=original_bytes,
        filename=original_path.name,
        extraction_model=extraction_model,
        config=config,
    )
    return artifacts.context


def _normalize(field: str, value: str) -> str:
    """Normalize raw text so comparisons across formats are fair."""
    text = (value or "").strip()
    if not text:
        return ""
    if field == "IBAN":
        iban_fmt, iban_compact, _ = validate_and_format_iban(text)
        if iban_compact:
            return iban_compact
        return "".join(text.split()).upper()
    if field == "amount":
        normalized, _ = normalize_amount_de(text)
        return normalized
    if field == "invoice_date":
        return text.replace(" ", "").replace("\u00a0", "")
    if field == "reference":
        return " ".join(text.split()).casefold()
    return text


def _normalized_generated_fields(context) -> Dict[str, str]:
    """Return normalized string values from the pipeline context."""
    return {
        key: _stringify_pdf_value(value).strip()
        for key, value in context.extracted_internal_norm.items()
    }


def compare_pdf_values(
    pdf_path: Path,
    *,
    config: Optional[AppConfig] = None,
    extraction_model: Optional[ExtractionModel] = None,
) -> Tuple[List[ComparisonResult], Optional[str]]:
    """Compare editable QR form fields with regenerated extraction outputs.

    Parameters
    ----------
    pdf_path : Path
        Path to the ``*_qr.pdf`` document under evaluation.
    config : AppConfig, optional
        Configuration describing field mappings.
    extraction_model : ExtractionModel, optional
        Explicit extraction strategy to reuse during regeneration.

    Returns
    -------
    tuple
        ``(comparisons, error_message)`` where ``error_message`` is ``None`` on success.
    """
    cfg = config or get_default_config()
    try:
        reader = _load_reader(pdf_path)
    except Exception as exc:  # pragma: no cover - depends on runtime files
        return ([], f"Failed to read '{pdf_path}': {exc}")
    form_values = cfg.map_form_fields(_extract_form_field_values(reader))
    original_invoice = _find_original_invoice(pdf_path)
    if original_invoice is None:
        return ([], f"No matching original invoice found for '{pdf_path}'.")
    try:
        context = _build_regenerated_context(
            original_invoice,
            extraction_model=extraction_model,
            config=cfg,
        )
    except Exception as exc:
        return ([], f"Failed to regenerate extraction for '{pdf_path}': {exc}")
    normalized_generated_fields = _normalized_generated_fields(context)
    comparisons: List[ComparisonResult] = []
    for field in EVALUATION_FIELDS:
        form_value = form_values.get(field, "")
        generated_value = normalized_generated_fields.get(field, "")
        normalized_form = _normalize(field, form_value)
        normalized_generated = _normalize(field, generated_value)
        evaluated = bool(form_value or generated_value)
        comparisons.append(
            ComparisonResult(
                pdf_path=pdf_path,
                field=field,
                form_value=form_value,
                generated_value=generated_value,
                normalized_form_value=normalized_form,
                normalized_generated_value=normalized_generated,
                evaluated=evaluated,
            )
        )
    return comparisons, None


def evaluate_directory(
    folder: Path,
    *,
    report_path: Path,
    pattern: str = "*_qr.pdf",
    recursive: bool = False,
    verbose: bool = False,
    config: Optional[AppConfig] = None,
    extraction_model: Optional[ExtractionModel] = None,
) -> Tuple[
    Dict[str, Dict[str, int]],
    Dict[str, int],
    Dict[str, int],
    Dict[str, List[str]],
]:
    """Evaluate every matching PDF in a folder and persist a JSONL report.

    Parameters
    ----------
    folder : Path
        Directory containing ``*_qr.pdf`` files.
    report_path : Path
        Destination for the JSONL report.
    pattern : str, default "*_qr.pdf"
        Glob describing which PDF names to inspect.
    recursive : bool, default False
        When ``True`` search subfolders.
    verbose : bool, default False
        Print per-file progress to stdout.
    config : AppConfig, optional
        Application configuration used for normalization.
    extraction_model : ExtractionModel, optional
        Explicit extraction strategy to reuse while regenerating contexts.

    Returns
    -------
    tuple
        Aggregated summary, overall stats, per-document stats, and per-file errors.
    """
    cfg = config or get_default_config()
    model = extraction_model or ExtractionModel_OCR_LLM()
    if recursive:
        pdf_files = sorted(folder.rglob(pattern))
    else:
        pdf_files = sorted(folder.glob(pattern))
    total_files = len(pdf_files)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Dict[str, int]] = {
        field: {"evaluated": 0, "correct": 0} for field in EVALUATION_FIELDS
    }
    overall = {"evaluated": 0, "correct": 0}
    doc_stats = {"documents": 0, "perfect": 0}
    per_file_errors: Dict[str, List[Dict[str, str]]] = {}
    with report_path.open("w", encoding="utf-8") as report_file:
        for idx, pdf_file in enumerate(pdf_files, start=1):
            if verbose:
                print(f"[{idx}/{total_files}] Evaluating {pdf_file}")
            comparisons, error = compare_pdf_values(
                pdf_file,
                config=cfg,
                extraction_model=model,
            )
            if error:
                print(error, file=sys.stderr)
                if verbose:
                    print(f"    Skipped due to error.")
                continue
            doc_had_data = False
            doc_all_correct = True
            doc_errors: List[Dict[str, str]] = []
            for comparison in comparisons:
                _write_report_row(report_file, comparison)
                _update_summary(summary[comparison.field], comparison)
                _update_summary(overall, comparison)
                if comparison.evaluated:
                    doc_had_data = True
                    if not comparison.matches:
                        doc_all_correct = False
                        doc_errors.append(
                            {
                                "field": comparison.field,
                                "form_value": comparison.form_value,
                                "generated_value": comparison.generated_value,
                            }
                        )
            if doc_had_data:
                doc_stats["documents"] += 1
                if doc_all_correct:
                    doc_stats["perfect"] += 1
                else:
                    per_file_errors[str(pdf_file)] = doc_errors
    return summary, overall, doc_stats, per_file_errors


def _write_report_row(handle, comparison: ComparisonResult) -> None:
    payload = {
        "file": str(comparison.pdf_path),
        "field": comparison.field,
        "form_value": comparison.form_value,
        "generated_value": comparison.generated_value,
        "normalized_form_value": comparison.normalized_form_value,
        "normalized_generated_value": comparison.normalized_generated_value,
        "matches": comparison.matches,
    }
    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _update_summary(stats: Dict[str, int], comparison: ComparisonResult) -> None:
    if not comparison.evaluated:
        return
    stats["evaluated"] += 1
    if comparison.matches:
        stats["correct"] += 1


def _format_scores(summary: Mapping[str, Mapping[str, int]]) -> List[str]:
    lines: List[str] = []
    for field, stats in summary.items():
        total = stats.get("evaluated", 0)
        correct = stats.get("correct", 0)
        pct = (correct / total * 100.0) if total else 0.0
        lines.append(f"{field}: {correct}/{total} correct ({pct:.1f}%)")
    return lines


def _print_overall_scores(overall: Dict[str, int], doc_stats: Dict[str, int]) -> None:
    total = overall.get("evaluated", 0)
    correct = overall.get("correct", 0)
    pct = (correct / total * 100.0) if total else 0.0
    print(f"Overall: {correct}/{total} correct ({pct:.1f}%)")

    doc_total = doc_stats.get("documents", 0)
    doc_perfect = doc_stats.get("perfect", 0)
    doc_pct = (doc_perfect / doc_total * 100.0) if doc_total else 0.0
    print(f"Perfect documents: {doc_perfect}/{doc_total} ({doc_pct:.1f}%)")


def _print_file_errors(per_file_errors: Mapping[str, List[Dict[str, str]]]) -> None:
    if not per_file_errors:
        print("All evaluated documents match across every field.")
        return
    print("Files with mismatched fields:")
    for file_path, entries in per_file_errors.items():
        if not entries:
            print(f"  - {file_path}: Unknown mismatch")
            continue
        for entry in entries:
            field = entry.get("field", "Unknown")
            form_value = entry.get("form_value", "")
            generated_value = entry.get("generated_value", "")
            print(
                f"  - {file_path} [{field}]: form='{form_value}' vs generated='{generated_value}'"
            )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for evaluating editable PDFs.

    Parameters
    ----------
    argv : Sequence[str], optional
        Optional argument list (defaults to :data:`sys.argv`).

    Returns
    -------
    int
        Process exit code (``0`` on success).
    """
    parser = argparse.ArgumentParser(
        description="Evaluate OCR results by comparing editable QR PDF fields with generated metadata."
    )
    parser.add_argument("--input-dir", required=True, help="Folder containing *_qr.pdf files.")
    parser.add_argument(
        "--report",
        help="Where to store the JSONL report (default: <input-dir>/ocr_evaluation_report.jsonl).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_EVAL_MODEL,
        help="LLM model identifier used to regenerate metadata (default: %(default)s).",
    )
    parser.add_argument(
        "--ocr",
        default=DEFAULT_OCR_PROVIDER,
        help="OCR provider used when regenerating invoices (default: %(default)s).",
    )
    parser.add_argument(
        "--mistral-ocr-model",
        default=DEFAULT_MISTRAL_OCR_MODEL,
        help="OCR model identifier for the Mistral provider (default: %(default)s).",
    )
    add_extraction_model_args(parser)
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print per-file evaluation progress.",
    )
    parser.add_argument(
        "--pattern",
        default="*_qr.pdf",
        help="Glob pattern for selecting PDFs (default: *_qr.pdf).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search for PDFs inside the input directory.",
    )
    parser.add_argument(
        "--config",
        help="Path to a YAML config file (default: bundled config).",
    )
    parser.add_argument(
        "--env-file",
        help="Path to API credentials (default: discover .env from the working directory).",
    )
    args = parser.parse_args(argv)

    if args.env_file:
        env_path = Path(args.env_file).expanduser().resolve()
        if not env_path.is_file():
            parser.error(f"Environment file not found: {env_path}")
        load_dotenv(env_path, override=False)
    else:
        load_dotenv(find_dotenv(usecwd=True), override=False)

    folder = Path(args.input_dir).expanduser().resolve()
    print(f"Evaluating PDFs in folder: {folder}")
    if not folder.exists():
        parser.error(f"Input directory not found: {folder}")
    if args.report:
        report_path = Path(args.report)
        if not report_path.is_absolute():
            report_path = (folder / report_path).resolve()
    else:
        report_path = folder / "ocr_evaluation_report.jsonl"
    extraction_model = resolve_extraction_model_from_args(args)
    app_config = load_config(args.config)
    summary, overall, doc_stats, per_file_errors = evaluate_directory(
        folder,
        report_path=report_path,
        pattern=args.pattern,
        recursive=args.recursive,
        verbose=args.verbose,
        extraction_model=extraction_model,
        config=app_config,
    )
    print(f"Report written to: {report_path}")
    _print_file_errors(per_file_errors)
    for line in _format_scores(summary):
        print(line)
    _print_overall_scores(overall, doc_stats)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
