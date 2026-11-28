from __future__ import annotations

import json
import os
import re
import sys
import types
import uuid
from datetime import datetime
from dataclasses import dataclass
from typing import Callable, Iterable, Tuple
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from segno import helpers as segno_helpers
from schwifty import IBAN as SchwiftyIBAN
from pypdf import PdfReader, PdfWriter

from . import dropbox_utils
from . import ocr_llm as _ocr_llm
from .config import AppConfig, get_default_config
from .extraction_models import ExtractionModel
from .llm import extract_fields_with_litellm  # re-exported for tests
from .ocr import make_ocr  # re-exported for test fixtures
from .ocr_llm import ExtractionModel_OCR_LLM
from .pdf_compression import compress_pdf_images
from .pdf_filters import should_process_pdf_path
from .pdf_generation import create_editable_invoice_pdf, embed_ocr_metadata
from .storage_handlers import (
    StorageHandler,
    StorageResult,
    ensure_dropbox_client,
    make_dropbox_handler,
    make_local_handler,
)
from .storage_handlers import autorename_local as _autorename_local

EPC_MIN_AMOUNT = 0.01
EPC_MAX_AMOUNT = 999_999_999.99
EPC_MAX_NAME_LENGTH = 70
DEFAULT_MAX_SOURCE_PDF_BYTES = 2_000_000  # 2 MB


def _resolve_max_pdf_size() -> int:
    value = os.getenv("MAX_PDF_SIZE")
    if not value:
        return DEFAULT_MAX_SOURCE_PDF_BYTES
    try:
        parsed = int(value)
    except ValueError:
        print(
            f"Invalid MAX_PDF_SIZE='{value}', falling back to {DEFAULT_MAX_SOURCE_PDF_BYTES} bytes",
            file=sys.stderr,
        )
        return DEFAULT_MAX_SOURCE_PDF_BYTES
    return max(parsed, 0)


MAX_SOURCE_PDF_BYTES = DEFAULT_MAX_SOURCE_PDF_BYTES


def _resolve_extraction_model_instance(extraction_model: Optional[ExtractionModel]) -> ExtractionModel:
    """Return ``extraction_model`` or the default OCR+LLM backend."""

    if extraction_model is not None:
        return extraction_model
    return ExtractionModel_OCR_LLM()


class _PipelineModule(types.ModuleType):
    def __setattr__(self, name, value):  # type: ignore[override]
        super().__setattr__(name, value)
        if name == "make_ocr":
            _ocr_llm.make_ocr = value
        elif name == "extract_fields_with_litellm":
            _ocr_llm.extract_fields_with_litellm = value


_module = sys.modules[__name__]
if not isinstance(_module, _PipelineModule):
    _module.__class__ = _PipelineModule  # type: ignore[assignment]


def build_epc_qr_png(recipient: str, iban: str, amount_number: Optional[float], reference: str) -> bytes:
    """Build an EPC-compliant QR code image.

    Parameters
    ----------
    recipient : str
        Recipient name that will appear in the QR payload.
    iban : str
        Destination IBAN used for the transfer.
    amount_number : float, optional
        Payment amount expressed in Euros. If ``None`` or outside the EPC
        allowed range (0.01-999999999.99) the payload falls back to ``0.01`` to
        keep the QR generator satisfied.
    reference : str
        Transfer reference/usage text embedded into the QR code.

    Returns
    -------
    bytes
        PNG bytes suitable for embedding inside the generated PDF.

    Examples
    --------
    >>> png = build_epc_qr_png("Clinic", "DE44500105175407324931", 42.15, "Invoice")
    >>> png.startswith(b"\\x89PNG")
    True
    """

    iban_normalized = re.sub(r"\s+", "", iban or "").upper()
    if len(iban_normalized) > 34:
        iban_normalized = iban_normalized[:34]
    if iban_normalized and len(iban_normalized) < 5:
        iban_normalized = iban_normalized.ljust(5, "0")

    recipient_name = (recipient or "").strip()
    if len(recipient_name) > EPC_MAX_NAME_LENGTH:
        recipient_name = recipient_name[:EPC_MAX_NAME_LENGTH]

    kwargs = dict(name=recipient_name, iban=iban_normalized, text=reference or "")
    amount_value: float = EPC_MIN_AMOUNT
    if amount_number is not None:
        try:
            candidate = float(amount_number)
        except (TypeError, ValueError):
            candidate = EPC_MIN_AMOUNT
        if EPC_MIN_AMOUNT <= candidate <= EPC_MAX_AMOUNT:
            amount_value = candidate
    kwargs["amount"] = amount_value
    qr = segno_helpers.make_epc_qr(**kwargs)
    buf = BytesIO()
    qr.save(buf, kind="png", scale=5)
    return buf.getvalue()


def ensure_pdf_size_limit(
    original_bytes: bytes,
    *,
    filename: str,
    max_bytes: Optional[int] = None,
) -> bytes:
    """Ensure a PDF payload stays below ``max_bytes`` by recompressing if necessary.

    Parameters
    ----------
    original_bytes : bytes
        Raw PDF bytes read from local storage or Dropbox.
    filename : str
        Human readable identifier used in error/debug messages.
    max_bytes : int, optional
        Maximum allowed payload size before OCR/extraction. Defaults to the
        current MAX_PDF_SIZE environment value, or 2 MB. Zero disables the limit.

    Returns
    -------
    bytes
        Original bytes when already under the limit, otherwise the recompressed
        document when it fits the constraint.

    Raises
    ------
    ValueError
        If recompression still exceeds ``max_bytes`` or the PDF cannot be parsed.
    """

    limit = _resolve_max_pdf_size() if max_bytes is None else int(max_bytes)
    if limit <= 0:
        return original_bytes
    current_size = len(original_bytes)
    if current_size <= limit:
        return original_bytes
    compressed = _compress_pdf_stream(original_bytes, filename)
    if len(compressed) > limit:
        compressed = compress_pdf_images(compressed, filename=filename, max_bytes=limit)
    compressed_size = len(compressed)
    if compressed_size <= limit:
        reduction_kib = (current_size - compressed_size) / 1024
        print(
            f"Compressed {filename} from {current_size / 1048576:.2f} MiB "
            f"to {compressed_size / 1048576:.2f} MiB (-{reduction_kib:.1f} KiB)",
            file=sys.stderr,
        )
        return compressed
    raise ValueError(
        f"{filename} is {current_size / 1048576:.2f} MiB and exceeds the "
        f"{limit / 1048576:.2f} MiB limit even after compression ({compressed_size / 1048576:.2f} MiB)."
    )


def _compress_pdf_stream(original_bytes: bytes, filename: str) -> bytes:
    try:
        reader = PdfReader(BytesIO(original_bytes))
    except Exception as exc:  # pragma: no cover - hydration errors are rare in tests
        raise ValueError(f"Unable to parse {filename} for compression: {exc}") from exc

    writer = PdfWriter()
    writer.clone_document_from_reader(reader)
    for new_page in writer.pages:
        try:
            new_page.compress_content_streams()
        except Exception:
            # Some pages (e.g., images only) cannot recompress their streams; keep them as-is.
            pass
    metadata = getattr(reader, "metadata", None)
    if metadata:
        try:
            writer.add_metadata(metadata)
        except Exception:
            pass
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def coerce_bool(value: object) -> Optional[bool]:
    """Convert arbitrary truthy values to booleans.

    Parameters
    ----------
    value : object
        User-supplied content such as strings, integers, or ``None``.

    Returns
    -------
    bool or None
        ``True``/``False`` when the value is understood, otherwise ``None``.

    Examples
    --------
    >>> coerce_bool(" yes ")
    True
    >>> coerce_bool("maybe") is None
    True
    """

    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "ja"}:
        return True
    if text in {"false", "0", "no", "n", "nein"}:
        return False
    return None


def normalize_amount_de(amount_str: Optional[str]) -> Tuple[str, Optional[float]]:
    """Normalize a German formatted amount string.

    Parameters
    ----------
    amount_str : str, optional
        Raw amount which can contain localized separators, currency symbols,
        and whitespace.

    Returns
    -------
    tuple of (str, float or None)
        The normalized text with ``.`` as decimal separator and a float
        representation when parsing succeeds.

    Examples
    --------
    >>> normalize_amount_de("1.234,50")
    ('1234.50', 1234.5)
    """

    if not amount_str:
        return "", None

    text = str(amount_str).strip()
    # Remove currency symbols, spaces (including NBSP), and apostrophes used as thousand separators.
    text = text.replace("€", "").replace(" ", "").replace("\xa0", "").replace("'", "")
    if not text:
        return "", None

    last_dot = text.rfind(".")
    last_comma = text.rfind(",")
    decimal_sep: Optional[str] = None

    if last_dot != -1 and last_comma != -1:
        # When both are present, whichever appears last is the decimal separator (common in mixed OCR).
        decimal_sep = "." if last_dot > last_comma else ","
    elif last_comma != -1:
        # Single comma: treat as decimal when 1–2 trailing digits, otherwise as thousands.
        if len(text) - last_comma - 1 in (1, 2):
            decimal_sep = ","
    elif last_dot != -1:
        # Single dot: treat as decimal when 1–2 trailing digits, otherwise as thousands.
        if len(text) - last_dot - 1 in (1, 2):
            decimal_sep = "."

    cleaned_parts: list[str] = []
    for ch in text:
        if ch.isdigit():
            cleaned_parts.append(ch)
            continue
        if decimal_sep and ch == decimal_sep:
            cleaned_parts.append(".")
            continue
        # Skip any other separators (thousands, stray punctuation).

    cleaned = "".join(cleaned_parts)

    # If OCR produced multiple decimals, collapse them after the first dot.
    if cleaned.count(".") > 1:
        integer, *fraction_parts = cleaned.split(".")
        cleaned = integer + "." + "".join(fraction_parts)

    try:
        value = float(cleaned)
        return f"{value:.2f}", value
    except Exception:
        return "", None


def validate_and_format_iban(iban_str: Optional[str]) -> Tuple[str, str, bool]:
    """Validate and normalize an IBAN string.

    Parameters
    ----------
    iban_str : str, optional
        IBAN as entered by the user.

    Returns
    -------
    tuple
        ``(formatted, compact, is_valid)`` where ``formatted`` keeps the human
        readable spacing and ``compact`` removes all whitespace.

    Examples
    --------
    >>> validate_and_format_iban("de44 5001 0517 5407 3249 31")
    ('DE44 5001 0517 5407 3249 31', 'DE44500105175407324931', True)
    """

    if iban_str is None:
        return "", "", False
    text = str(iban_str).strip()
    if not text:
        return "", "", False
    normalized = re.sub(r"\s+", "", text).upper()
    if not normalized:
        return "", "", False
    try:
        iban_obj = SchwiftyIBAN(normalized)
    except (ValueError, AttributeError, TypeError):
        return text, "", False
    return iban_obj.formatted, iban_obj.compact, True


def sanitize_filename(name: str) -> str:
    """Normalize invoice-derived filenames for safe filesystem use.

    Parameters
    ----------
    name : str
        Raw filename that may include whitespace or forbidden characters.

    Returns
    -------
    str
        Sanitized filename that avoids path traversal and reserved symbols.

    Examples
    --------
    >>> sanitize_filename("  invoice:/\\bad  ")
    'invoice-bad'
    """

    name = name.strip()
    name = re.sub(r"[\r\n\t]+", "", name)
    name = re.sub(r"[\\/:*?\"<>|]+", "-", name)
    name = name.replace("..", ".")
    name = re.sub(r"\s+", "_", name)
    return name


def sanitize_metadata_key(key: str, prefix: str = "Extracted_") -> str:
    """Convert arbitrary extraction field names into PDF metadata keys.

    Parameters
    ----------
    key : str
        Original field label.
    prefix : str, optional
        Prefix applied to the sanitized name to avoid clashing with real PDF
        metadata entries. Defaults to ``"Extracted_"``.

    Returns
    -------
    str
        Upper/lower-case alphanumeric key separated by underscores.

    Examples
    --------
    >>> sanitize_metadata_key("Zahlungsempfänger")
    'Extracted_Zahlungsempf_nger'
    """

    cleaned = re.sub(r"[^0-9A-Za-z]+", "_", key).strip("_")
    if not cleaned:
        cleaned = "Field"
    return f"{prefix}{cleaned}"


DATE_INPUT_FORMATS = [
    "%d.%m.%Y",
    "%d.%m.%y",
    "%d-%m-%Y",
    "%d-%m-%y",
    "%Y-%m-%d",
    "%Y.%m.%d",
    "%Y/%m/%d",
    "%d/%m/%Y",
    "%d/%m/%y",
]


def _date_candidates(date_text: str) -> Iterable[str]:
    text = (date_text or "").strip()
    if not text:
        return []
    compact = re.sub(r"\s+", "", text)
    candidates = {
        compact,
        compact.replace("/", "."),
        compact.replace("-", "."),
        compact.replace("/", "-"),
    }
    for candidate in list(candidates):
        candidates.add(candidate.replace(".", "-"))
    return candidates


def _parse_invoice_date(date_text: str) -> Optional[datetime]:
    """Return the first parseable :class:`datetime` for ``date_text``."""

    for candidate in _date_candidates(date_text):
        for fmt in DATE_INPUT_FORMATS:
            try:
                return datetime.strptime(candidate, fmt)
            except ValueError:
                continue
    return None


NormalizationFn = Callable[
    [Dict[str, object], Dict[str, object], Dict[str, object]],
    Tuple[Dict[str, object], Dict[str, object]],
]


def normalize_iban_field(
    normalized_data: Dict[str, object],
    extracted_data: Dict[str, object],
    artifacts: Dict[str, object],
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Normalize IBAN text, keep artifacts, and propagate validation flags.

    Parameters
    ----------
    normalized_data : dict
        In-progress normalization payload mutated in place.
    extracted_data : dict
        Raw internal payload (already mapped to internal field names).
    artifacts : dict
        Accumulator for cross-cutting metadata such as validation booleans.

    Returns
    -------
    tuple(dict, dict)
        Updated ``normalized_data`` and ``artifacts``.
    """

    original_iban_value = extracted_data.get("IBAN")
    iban_fmt, iban_compact, iban_ok = validate_and_format_iban(original_iban_value)
    normalized_data["IBAN"] = iban_fmt
    normalized_data["_iban_valid"] = iban_ok
    artifacts.update(
        {
            "iban_fmt": iban_fmt,
            "iban_compact": iban_compact,
            "iban_ok": iban_ok,
            "original_iban_value": original_iban_value,
        }
    )
    return normalized_data, artifacts


def normalize_amount_field(
    normalized_data: Dict[str, object],
    extracted_data: Dict[str, object],
    artifacts: Dict[str, object],
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Normalize amount strings and retain numeric equivalents."""

    amount_norm, amount_float = normalize_amount_de(extracted_data.get("amount"))
    normalized_data["amount"] = amount_norm
    artifacts.update({"amount_norm": amount_norm, "amount_float": amount_float})
    return normalized_data, artifacts


def normalize_invoice_date_field(
    normalized_data: Dict[str, object],
    extracted_data: Dict[str, object],
    artifacts: Dict[str, object],
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Normalize invoice_date into DD.MM.YYYY when parsable."""

    invoice_date_value = (normalized_data.get("invoice_date") or "").strip()
    parsed = _parse_invoice_date(invoice_date_value)
    if parsed:
        normalized_data["invoice_date"] = parsed.strftime("%d.%m.%Y")
    elif invoice_date_value:
        normalized_data["invoice_date"] = invoice_date_value
    return normalized_data, artifacts


def normalize_reason_field(
    normalized_data: Dict[str, object],
    extracted_data: Dict[str, object],
    artifacts: Dict[str, object],
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Lower-case the reason field for downstream filename consistency."""

    reason_value = (normalized_data.get("reason") or "").strip()
    normalized_data["reason"] = reason_value.lower()
    return normalized_data, artifacts


def apply_normalization_pipeline(
    normalized_data: Dict[str, object],
    extracted_data: Dict[str, object],
    pipeline: Iterable[NormalizationFn],
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Apply each normalization function in order, returning artifacts."""

    artifacts: Dict[str, object] = {}
    current = normalized_data
    for func in pipeline:
        current, artifacts = func(current, extracted_data, artifacts)
    return current, artifacts


NORMALIZATION_PIPELINE: Tuple[NormalizationFn, ...] = (
    normalize_iban_field,
    normalize_amount_field,
    normalize_invoice_date_field,
    normalize_reason_field,
)


def build_new_name(extracted: Dict[str, object], amount_norm: str) -> str:
    """Create a deterministic filename using invoice metadata.

    Parameters
    ----------
    extracted : dict
        Internal normalized extraction payload.
    amount_norm : str
        Amount string produced by :func:`normalize_amount_de`.

    Returns
    -------
    str
        Sanitized filename without extension.

    Examples
    --------
    >>> build_new_name({"invoice_date": "2024-01-01", "reason": "Check"}, "50.00")
    '01.01.24_check_50.00'
    """

    raw_date = (extracted.get("invoice_date") or "").strip()
    parsed_date = _parse_invoice_date(raw_date)
    if parsed_date is None:
        date = raw_date
    else:
        date = parsed_date.strftime("%d.%m.%y")
    reason = (extracted.get("reason") or "").strip().lower()
    base = f"{date}_{reason}_{amount_norm}".strip("_")
    return sanitize_filename(base)


@dataclass
class ExtractionContext:
    """Normalized artifacts produced by OCR/LLM extraction."""

    pages_md: str
    extracted_internal_raw: Dict[str, object]
    extracted_internal_norm: Dict[str, object]
    extracted_display: Dict[str, object]
    amount_norm: str
    amount_float: Optional[float]
    iban_fmt: str
    iban_compact: str
    iban_ok: bool
    iban_warning: Optional[str]
    original_iban_text: str
    original_iban_compact: str
    has_original_iban: bool
    has_iban: bool
    llm_prescription: Optional[bool]
    is_prescription: bool


@dataclass
class InvoiceArtifacts:
    """Artifacts required to persist invoice outputs and metadata."""

    artifact_base: str
    qr_pdf_bytes: Optional[bytes]
    pages_md: str
    context: ExtractionContext


@dataclass
class InvoiceJobStatus:
    """Status entry returned when iterating through invoice jobs."""

    path: str
    storage: str
    result: Optional[Dict[str, object]]
    error: Optional[Exception] = None

    @property
    def success(self) -> bool:
        return self.error is None


@dataclass
class JobStream:
    """Lazy iterator plus metadata for batch invoice processing."""

    iterator: Iterator[InvoiceJobStatus]
    total: int
    skipped: int = 0


@dataclass
class StorageBackend:
    """Descriptor grouping handler factories and listing hooks for a storage."""

    name: str
    make_handler: Callable[[object], StorageHandler]
    list_candidates: Optional[Callable[[object, bool], Tuple[List[object], int]]] = None


def list_local_pdf_candidates(folder: Path, recursive: bool) -> Tuple[List[Path], int]:
    """Return PDF paths that still require processing inside ``folder``."""

    iterator = folder.rglob("*") if recursive else folder.glob("*")
    pdfs = sorted(p for p in iterator if p.is_file() and p.suffix.casefold() == ".pdf")
    candidates = [p for p in pdfs if should_process_pdf_path(p)]
    skipped = len(pdfs) - len(candidates)
    return candidates, skipped


def build_local_backend(*, output_dir: Optional[str]) -> StorageBackend:
    """Return a :class:`StorageBackend` configured for local filesystem runs."""

    def _make_handler(source: object) -> StorageHandler:
        return make_local_handler(input_path=str(source), output_dir=output_dir)

    def _list(folder: object, recursive: bool) -> Tuple[List[Path], int]:
        path = folder if isinstance(folder, Path) else Path(str(folder)).expanduser().resolve()
        return list_local_pdf_candidates(path, recursive)

    return StorageBackend(name="local", make_handler=_make_handler, list_candidates=_list)


def build_dropbox_backend(*, client) -> StorageBackend:
    """Return a :class:`StorageBackend` configured for Dropbox runs."""

    def _make_handler(source: object) -> StorageHandler:
        return make_dropbox_handler(dropbox_path=str(source), client=client)

    def _list(folder: object, recursive: bool) -> Tuple[List[str], int]:
        return dropbox_utils.list_dropbox_candidates(client, str(folder), recursive=recursive)

    return StorageBackend(name="dropbox", make_handler=_make_handler, list_candidates=_list)

def process_invoice_bytes(
    *,
    original_bytes: bytes,
    filename: str,
    extraction_model: Optional[ExtractionModel] = None,
    config: Optional[AppConfig] = None,
) -> InvoiceArtifacts:
    """Extract structured data from raw bytes and build supporting PDFs.

    Parameters
    ----------
    original_bytes : bytes
        Original PDF contents.
    filename : str
        Name of the source file (used in OCR metadata).
    extraction_model : ExtractionModel, optional
        Concrete extraction strategy (OCR+LLM or VLLM).
    config : AppConfig, optional
        Application configuration describing prompts and field mappings.

    Returns
    -------
    InvoiceArtifacts
        Container with the normalized context, QR PDF bytes, and derived
        artifact base name.
    """

    cfg = config or get_default_config()
    model = _resolve_extraction_model_instance(extraction_model)
    context = build_extraction_context(
        original_bytes=original_bytes,
        filename=filename,
        extraction_model=model,
        config=cfg,
    )
    artifact_base = _build_artifact_base(context)
    qr_pdf_bytes = _build_qr_pdf_bytes(context, cfg)
    return InvoiceArtifacts(
        artifact_base=artifact_base,
        qr_pdf_bytes=qr_pdf_bytes,
        pages_md=context.pages_md,
        context=context,
    )


def _process_with_handler(
    handler: StorageHandler,
    *,
    extraction_model: Optional[ExtractionModel],
    verbose: bool,
    debug: bool,
    config: Optional[AppConfig],
    emit_result: bool,
) -> Dict[str, object]:
    """Backward-compatible helper that mirrors ``process_storage_invoice``.

    This exists for legacy callers/tests that invoke the previous private
    helper name directly. It performs the same steps as
    :func:`process_storage_invoice` but operates on an already constructed
    ``StorageHandler`` instance.
    """

    cfg = config or get_default_config()
    model = _resolve_extraction_model_instance(extraction_model)
    try:
        original_bytes, filename = handler.read_source()
        prepared_bytes = ensure_pdf_size_limit(
            original_bytes,
            filename=filename,
        )
        if prepared_bytes is not original_bytes:
            handler.replace_source(prepared_bytes)
        artifacts = process_invoice_bytes(
            original_bytes=prepared_bytes,
            filename=filename,
            extraction_model=model,
            config=cfg,
        )
        if verbose:
            print("Normalized extraction:", file=sys.stderr)
            print(json.dumps(artifacts.context.extracted_display, ensure_ascii=False, indent=2), file=sys.stderr)
        storage_result = handler.finalize_success(artifacts, debug=debug)
        payload = {
            "input_path": storage_result.input_path,
            "moved_original_to": storage_result.new_original_path,
            "uploaded_pdf_to": storage_result.qr_pdf_path,
            "uploaded_markdown_to": storage_result.markdown_path,
            "storage": storage_result.storage,
            "iban_valid": artifacts.context.iban_ok,
            "is_prescription": artifacts.context.is_prescription,
            "extracted": artifacts.context.extracted_display,
        }
        if emit_result:
            print(json.dumps(payload, ensure_ascii=False))
        return payload
    except Exception as exc:  # pragma: no cover - handled by tests when triggered
        handler.handle_failure(exc)
        raise


def process_storage_invoice(
    source: object,
    *,
    backend: StorageBackend,
    extraction_model: Optional[ExtractionModel] = None,
    verbose: bool = False,
    debug: bool = False,
    emit_result: bool = True,
    config: Optional[AppConfig] = None,
) -> Dict[str, object]:
    """Process a single invoice using ``backend`` regardless of storage type."""

    handler = backend.make_handler(source)
    return _process_with_handler(
        handler,
        extraction_model=extraction_model,
        verbose=verbose,
        debug=debug,
        config=config,
        emit_result=emit_result,
    )


def _build_artifact_base(context: ExtractionContext) -> str:
    base_name = build_new_name(context.extracted_internal_norm, context.amount_norm)
    if context.is_prescription:
        base_name = sanitize_filename(f"{base_name}_prescription")
    base_name = sanitize_filename(base_name)
    if not base_name:
        raise RuntimeError("Empty new filename; check extracted fields.")
    return base_name


def _table_data_for_pdf(extracted_display: Dict[str, object], config: AppConfig) -> Dict[str, object]:
    pdf_hidden_fields = {"_is_prescription_llm", "_iban_valid", "_is_prescription"}
    is_prescription_field = config.fields.get("is_prescription")
    if is_prescription_field:
        pdf_hidden_fields.add(is_prescription_field.external)
    return {k: v for k, v in extracted_display.items() if k not in pdf_hidden_fields}


def _build_pdf_metadata(extracted_internal: Dict[str, object]) -> Dict[str, object]:
    extracted_json = json.dumps(extracted_internal, ensure_ascii=False)
    meta_entries: Dict[str, object] = {"ExtractedJSON": extracted_json}
    used_keys = set(meta_entries.keys())
    for field_name, field_value in extracted_internal.items():
        meta_key = sanitize_metadata_key(field_name)
        original_key = meta_key
        suffix = 1
        while meta_key in used_keys:
            suffix += 1
            meta_key = f"{original_key}_{suffix}"
        meta_entries[meta_key] = field_value
        used_keys.add(meta_key)
    return meta_entries


def _select_qr_iban(context: ExtractionContext) -> str:
    if context.iban_ok:
        return context.iban_compact
    if context.has_original_iban:
        qr_iban = context.original_iban_compact or context.original_iban_text
        if qr_iban and len(qr_iban) < 5:
            qr_iban = qr_iban.ljust(5)
        return qr_iban
    return ""


def _build_qr_pdf_bytes(context: ExtractionContext, config: AppConfig) -> Optional[bytes]:
    if context.is_prescription or not context.has_iban:
        return None
    table_data = _table_data_for_pdf(context.extracted_display, config)
    recipient = (context.extracted_internal_norm.get("recipient") or "").strip()
    reference = (context.extracted_internal_norm.get("reference") or "").strip()
    qr_png = build_epc_qr_png(
        recipient,
        _select_qr_iban(context),
        context.amount_float,
        reference,
    )
    form_token = uuid.uuid4().hex
    pdf_qr_bytes = create_editable_invoice_pdf(
        table_data=table_data,
        qr_png_bytes=qr_png,
        warning=context.iban_warning,
        form_token=form_token,
    )
    metadata = _build_pdf_metadata(context.extracted_internal_norm)
    metadata["FormToken"] = form_token
    return embed_ocr_metadata(
        pdf_qr_bytes,
        context.pages_md,
        extra_metadata=metadata,
    )
def _iter_sources(
    candidates: Iterable[object],
    *,
    storage: str,
    backend: StorageBackend,
    extraction_model: Optional[ExtractionModel],
    verbose: bool,
    debug: bool,
    config: Optional[AppConfig],
    emit_result: bool,
    total_candidates: Optional[int] = None,
    skipped_candidates: int = 0,
) -> JobStream:
    def _processor(source: object) -> Dict[str, object]:
        return process_storage_invoice(
            source,
            backend=backend,
            extraction_model=extraction_model,
            verbose=verbose,
            debug=debug,
            config=config,
            emit_result=emit_result,
        )

    iterator = _iterate_candidates(candidates, storage=storage, processor=_processor)
    resolved_total = total_candidates if total_candidates is not None else 0
    return JobStream(iterator=iterator, total=resolved_total, skipped=skipped_candidates)
def _iterate_candidates(
    candidates: Iterable,
    *,
    storage: str,
    processor: Callable[[object], Dict[str, object]],
) -> Iterator[InvoiceJobStatus]:
    for candidate in candidates:
        path_str = str(candidate)
        try:
            result = processor(candidate)
            yield InvoiceJobStatus(path=path_str, storage=storage, result=result)
        except Exception as exc:
            yield InvoiceJobStatus(path=path_str, storage=storage, result=None, error=exc)


def iter_storage_folder(
    folder: object,
    *,
    backend: StorageBackend,
    recursive: bool,
    extraction_model: Optional[ExtractionModel] = None,
    verbose: bool,
    debug: bool,
    emit_result: bool = True,
    config: Optional[AppConfig] = None,
) -> JobStream:
    """Iterate invoices for any backend that provides a listing hook."""

    if backend.list_candidates is None:
        raise ValueError(f"Storage backend '{backend.name}' does not support folder iteration.")
    cfg = config or get_default_config()
    candidates, skipped = backend.list_candidates(folder, recursive)
    total = len(candidates) if hasattr(candidates, "__len__") else 0
    model = _resolve_extraction_model_instance(extraction_model)
    return _iter_sources(
        candidates,
        storage=backend.name,
        backend=backend,
        extraction_model=model,
        verbose=verbose,
        debug=debug,
        config=cfg,
        emit_result=emit_result,
        total_candidates=total,
        skipped_candidates=skipped,
    )


def build_extraction_context(
    *,
    filename: str,
    original_bytes: Optional[bytes] = None,
    extraction_model: Optional[ExtractionModel] = None,
    pages_md: Optional[str] = None,
    extracted: Optional[Dict[str, object]] = None,
    config: Optional[AppConfig] = None,
) -> ExtractionContext:
    """Build an :class:`ExtractionContext` for downstream PDF generation.

    Parameters
    ----------
    filename : str
        Original filename used for metadata.
    original_bytes : bytes, optional
        Raw file contents. Required when ``pages_md`` or ``extracted`` are not
        provided.
    extraction_model : ExtractionModel
        Strategy that produces markdown pages and structured fields.
    pages_md : str, optional
        Pre-computed OCR markdown.
    extracted : dict, optional
        Pre-computed structured extraction payload.
    config : AppConfig, optional
        Application configuration containing prompt/field mapping definitions.

    Returns
    -------
    ExtractionContext
        Normalized context with helper metadata (IBAN validation, QR hints, etc.).
    """

    cfg = config or get_default_config()
    model = _resolve_extraction_model_instance(extraction_model)
    resolved_pages = pages_md
    resolved_extracted = extracted
    if resolved_extracted is None or resolved_pages is None:
        if original_bytes is None:
            raise ValueError("original_bytes are required when OCR data is missing.")
        result = model.run(filename=filename, original_bytes=original_bytes, config=cfg)
        if resolved_pages is None:
            resolved_pages = result.pages_md
        if resolved_extracted is None:
            resolved_extracted = result.extracted
    if resolved_pages is None:
        resolved_pages = ""
    if resolved_extracted is None:
        raise ValueError("Extraction data is missing; ensure the extraction model returned fields.")
    internal_raw = cfg.to_internal(resolved_extracted)
    internal_norm, artifacts = apply_normalization_pipeline(
        dict(internal_raw), internal_raw, NORMALIZATION_PIPELINE
    )
    prescription_flags = _derive_prescription_flags(
        internal_norm,
        internal_raw,
        iban_ok=artifacts.get("iban_ok", False),
        original_iban_value=artifacts.get("original_iban_value"),
    )
    display_norm = cfg.to_external(internal_norm)
    # Preserve original localized labels handed in by the extractor so display
    # payloads stay familiar (e.g., "Datum der Rechnung").
    for original_key in resolved_extracted.keys():
        mapped_internal = cfg.external_to_internal.get(original_key)
        if (
            mapped_internal
            and original_key not in display_norm
            and mapped_internal in internal_norm
        ):
            display_norm[original_key] = internal_norm[mapped_internal]

    return ExtractionContext(
        pages_md=resolved_pages,
        extracted_internal_raw=internal_raw,
        extracted_internal_norm=internal_norm,
        extracted_display=display_norm,
        amount_norm=artifacts.get("amount_norm", ""),
        amount_float=artifacts.get("amount_float"),
        iban_fmt=artifacts.get("iban_fmt", ""),
        iban_compact=artifacts.get("iban_compact", ""),
        iban_ok=artifacts.get("iban_ok", False),
        iban_warning=prescription_flags["iban_warning"],
        original_iban_text=prescription_flags["original_iban_text"],
        original_iban_compact=prescription_flags["original_iban_compact"],
        has_original_iban=prescription_flags["has_original_iban"],
        has_iban=prescription_flags["has_iban"],
        llm_prescription=prescription_flags["llm_prescription"],
        is_prescription=prescription_flags["is_prescription"],
    )
def _derive_prescription_flags(
    internal_norm: Dict[str, object],
    internal_raw: Dict[str, object],
    *,
    iban_ok: bool,
    original_iban_value: object,
) -> Dict[str, object]:
    """Compute derived prescription metadata and warning flags."""

    original_iban_text = str(original_iban_value or "").strip()
    original_iban_compact = re.sub(r"\s+", "", original_iban_text).upper()
    has_original_iban = bool(original_iban_text)
    has_iban = bool((internal_norm.get("IBAN") or "").strip())
    llm_prescription = coerce_bool(internal_raw.get("is_prescription"))
    iban_warning: Optional[str] = None
    if has_original_iban and not iban_ok:
        iban_warning = "WARNING: IBAN is invalid. QR code uses the supplied value."
    # Respect explicit extractor signals; only fall back to missing IBAN when unspecified.
    if llm_prescription is None:
        is_prescription = not has_iban
    else:
        is_prescription = llm_prescription is True
    internal_norm["_is_prescription_llm"] = llm_prescription
    internal_norm["_is_prescription"] = is_prescription
    return {
        "iban_warning": iban_warning,
        "original_iban_text": original_iban_text,
        "original_iban_compact": original_iban_compact,
        "has_original_iban": has_original_iban,
        "has_iban": has_iban,
        "llm_prescription": llm_prescription,
        "is_prescription": is_prescription,
    }
