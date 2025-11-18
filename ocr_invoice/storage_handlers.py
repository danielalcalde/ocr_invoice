from __future__ import annotations

import sys
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Optional, Protocol, Tuple, TYPE_CHECKING

try:  # Optional dependency
    import dropbox  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    dropbox = None  # type: ignore

from . import dropbox_utils

if TYPE_CHECKING:
    from .pipeline import InvoiceArtifacts

PROCESSED_BILL_SUFFIX = "_bill"
FAILED_SUFFIX = "_unknown"


def autorename_local(source: Path, target: Path) -> Path:
    """Rename ``source`` to ``target`` while avoiding collisions.

    Parameters
    ----------
    source : Path
        Existing file path.
    target : Path
        Desired target path.

    Returns
    -------
    Path
        Final absolute path of the renamed file.
    """

    resolved_source = source.resolve()
    candidate = target
    if resolved_source == candidate.resolve():
        return resolved_source

    counter = 1
    while candidate.exists():
        candidate = target.with_name(f"{target.stem}_{counter}{target.suffix}")
        counter += 1
    source.rename(candidate)
    return candidate.resolve()


def _processed_stem(base: str, is_prescription: bool) -> str:
    if is_prescription:
        return base
    if base.endswith(PROCESSED_BILL_SUFFIX):
        return base
    return f"{base}{PROCESSED_BILL_SUFFIX}"


def _format_error_log(exc: Exception) -> str:
    tb = traceback.format_exc()
    return f"{type(exc).__name__}: {exc}\n\n{tb}"


def _report_processing_error(path: str, exc: Exception, log_path: Optional[str] = None) -> None:
    message = f"Failed to process {path}: {exc}"
    if log_path:
        message += f" (details in {log_path})"
    print(message, file=sys.stderr)


def _mark_unknown_local(path: Path) -> Optional[Path]:
    try:
        if not path.exists():
            return None
        if path.stem.endswith(FAILED_SUFFIX):
            return path
        target = path.with_name(f"{path.stem}{FAILED_SUFFIX}{path.suffix}")
        return autorename_local(path, target)
    except Exception:
        return None


def _mark_unknown_dropbox(client, path: PurePosixPath) -> PurePosixPath:
    try:
        lower_name = path.name.lower()
        if lower_name.endswith(f"{FAILED_SUFFIX}.pdf"):
            return path
        target = path.with_name(f"{path.stem}{FAILED_SUFFIX}{path.suffix}")
        client.files_move_v2(str(path), str(target), autorename=True)
        return target
    except Exception:
        return path


def _write_error_log_local(renamed_path: Optional[Path], exc: Exception) -> Optional[Path]:
    try:
        if renamed_path is None:
            return None
        log_path = renamed_path.with_suffix(".log")
        log_path.write_text(_format_error_log(exc), encoding="utf-8")
        return log_path
    except Exception:
        return None


def _write_error_log_dropbox(client, renamed_path: PurePosixPath, exc: Exception) -> Optional[PurePosixPath]:
    try:
        log_path = renamed_path.with_suffix(".log")
        client.files_upload(
            _format_error_log(exc).encode("utf-8"),
            str(log_path),
            mode=dropbox.files.WriteMode("overwrite"),
            mute=True,
        )
        return log_path
    except Exception:
        return None


def _handle_processing_failure(
    *,
    exc: Exception,
    original_display: str,
    rename: Callable[[], Optional[object]],
    write_log: Callable[[object, Exception], Optional[object]],
) -> None:
    renamed = rename()
    log_result = write_log(renamed, exc)
    log_display = str(log_result) if log_result is not None else None
    _report_processing_error(original_display, exc, log_display)


@dataclass
class StorageResult:
    """Result returned by storage handlers when persistence succeeds."""

    input_path: str
    storage: str
    new_original_path: str
    qr_pdf_path: Optional[str]
    markdown_path: Optional[str]


class StorageHandler(Protocol):
    """Interface implemented by storage backends."""

    def read_source(self) -> Tuple[bytes, str]:
        """Return the raw bytes and filename of the invoice source."""
        ...

    def replace_source(self, new_bytes: bytes) -> None:
        """Persist recompressed source bytes back to storage."""
        ...

    def finalize_success(self, artifacts: "InvoiceArtifacts", *, debug: bool) -> StorageResult:
        """Persist generated artifacts and return their locations."""
        ...

    def handle_failure(self, exc: Exception) -> None:
        """React to a processing failure (rename file, log error, etc.)."""
        ...


class _BaseStorageHandler(StorageHandler, ABC):
    storage_name: str

    @property
    @abstractmethod
    def input_identifier(self) -> str:
        ...

    @abstractmethod
    def _move_original(self, artifacts: "InvoiceArtifacts", debug: bool) -> Tuple[str, str]:
        ...

    @abstractmethod
    def _write_qr_pdf(self, artifact_base: str, artifacts: "InvoiceArtifacts") -> Optional[str]:
        ...

    @abstractmethod
    def _write_markdown(self, artifact_base: str, artifacts: "InvoiceArtifacts", debug: bool) -> Optional[str]:
        ...

    @abstractmethod
    def replace_source(self, new_bytes: bytes) -> None:
        ...

    @abstractmethod
    def _rename_failed(self) -> Optional[object]:
        ...

    @abstractmethod
    def _write_error_log(self, renamed: Optional[object], exc: Exception) -> Optional[object]:
        ...

    def finalize_success(self, artifacts: "InvoiceArtifacts", *, debug: bool) -> StorageResult:
        """Persist generated artifacts and return their paths."""

        new_original_path, artifact_base = self._move_original(artifacts, debug)
        qr_pdf_path = self._write_qr_pdf(artifact_base, artifacts)
        markdown_path = self._write_markdown(artifact_base, artifacts, debug)
        return StorageResult(
            input_path=self.input_identifier,
            storage=self.storage_name,
            new_original_path=new_original_path,
            qr_pdf_path=qr_pdf_path,
            markdown_path=markdown_path,
        )

    def handle_failure(self, exc: Exception) -> None:
        """Rename the failing source and persist an accompanying error log."""

        _handle_processing_failure(
            exc=exc,
            original_display=self.input_identifier,
            rename=self._rename_failed,
            write_log=self._write_error_log,
        )


class LocalStorageHandler(_BaseStorageHandler):
    """Persist processed invoices on the local filesystem."""

    storage_name = "local"

    def __init__(self, input_path: str, output_dir: Optional[str]):
        """Create a handler rooted at ``input_path`` and ``output_dir``.

        Parameters
        ----------
        input_path : str
            Location of the PDF invoice.
        output_dir : str, optional
            Destination directory for artifacts (defaults to the source folder).
        """
        self.source_path = Path(input_path).expanduser().resolve()
        self.destination_dir = Path(output_dir).expanduser().resolve() if output_dir else self.source_path.parent
        self.destination_dir.mkdir(parents=True, exist_ok=True)
        self.active_source = self.source_path

    @property
    def input_identifier(self) -> str:
        """Return the absolute source path used for logging."""
        return str(self.source_path)

    def read_source(self) -> Tuple[bytes, str]:
        """Read the original PDF bytes from disk.

        Returns
        -------
        tuple
            Raw bytes and filename used downstream.
        """
        if not self.source_path.exists():
            raise FileNotFoundError(f"Input file not found: {self.source_path}")
        return self.source_path.read_bytes(), self.source_path.name

    def replace_source(self, new_bytes: bytes) -> None:
        """Overwrite the local PDF with recompressed bytes."""

        self.source_path.write_bytes(new_bytes)

    def _move_original(self, artifacts: "InvoiceArtifacts", debug: bool) -> Tuple[str, str]:
        artifact_base = artifacts.artifact_base
        if not debug:
            processed_stem = _processed_stem(artifact_base, artifacts.context.is_prescription)
            target_path = self.destination_dir / f"{processed_stem}.pdf"
            final_path = autorename_local(self.source_path, target_path)
            self.active_source = final_path
            return str(final_path), final_path.stem
        return str(self.source_path), artifact_base

    def _write_qr_pdf(self, artifact_base: str, artifacts: "InvoiceArtifacts") -> Optional[str]:
        if not artifacts.qr_pdf_bytes:
            return None
        qr_pdf_file = self.destination_dir / f"{artifact_base}_qr.pdf"
        qr_pdf_file.write_bytes(artifacts.qr_pdf_bytes)
        return str(qr_pdf_file)

    def _write_markdown(self, artifact_base: str, artifacts: "InvoiceArtifacts", debug: bool) -> Optional[str]:
        if not debug:
            return None
        markdown_file = self.destination_dir / f"{artifact_base}_ocr.md"
        markdown_file.write_text(artifacts.pages_md, encoding="utf-8")
        return str(markdown_file)

    def _rename_failed(self) -> Optional[Path]:
        return _mark_unknown_local(self.active_source)

    def _write_error_log(self, renamed: Optional[Path], exc: Exception) -> Optional[Path]:
        target = renamed or self.active_source
        return _write_error_log_local(target, exc)


class DropboxStorageHandler(_BaseStorageHandler):
    """Persist processed invoices inside Dropbox."""

    storage_name = "dropbox"

    def __init__(self, dropbox_path: str, client):
        """Create a handler rooted at ``dropbox_path`` using ``client``.

        Parameters
        ----------
        dropbox_path : str
            Remote Dropbox location of the invoice.
        client : dropbox.Dropbox
            Authenticated Dropbox client.
        """
        self.original_path = PurePosixPath(dropbox_path)
        self.active_path = self.original_path
        self.client = client

    @property
    def input_identifier(self) -> str:
        """Return the Dropbox path shown in logs and JSON results."""
        return str(self.original_path)

    def read_source(self) -> Tuple[bytes, str]:
        """Download the original invoice from Dropbox.

        Returns
        -------
        tuple
            Raw bytes and filename.
        """
        _, res = self.client.files_download(str(self.active_path))
        return res.content, self.active_path.name

    def replace_source(self, new_bytes: bytes) -> None:
        """Upload the recompressed PDF back to the active Dropbox path."""

        self.client.files_upload(
            new_bytes,
            str(self.active_path),
            mode=dropbox.files.WriteMode("overwrite"),
            mute=True,
        )

    def _move_original(self, artifacts: "InvoiceArtifacts", debug: bool) -> Tuple[str, str]:
        artifact_base = artifacts.artifact_base
        if not debug:
            processed_stem = _processed_stem(artifact_base, artifacts.context.is_prescription)
            target_path = self.active_path.with_name(f"{processed_stem}.pdf")
            relocation = self.client.files_move_v2(str(self.active_path), str(target_path), autorename=True)
            metadata = getattr(relocation, "metadata", None)
            display_path: Optional[str] = None
            final_name: Optional[str] = None
            if metadata is not None:
                display_path = getattr(metadata, "path_display", None) or getattr(metadata, "path_lower", None)
                final_name = getattr(metadata, "name", None)
            new_original_path = display_path or str(target_path)
            self.active_path = PurePosixPath(new_original_path)
            name_for_base = final_name or self.active_path.name
            artifact_base = PurePosixPath(name_for_base).stem
            return new_original_path, artifact_base
        return str(self.active_path), artifact_base

    def _write_qr_pdf(self, artifact_base: str, artifacts: "InvoiceArtifacts") -> Optional[str]:
        if not artifacts.qr_pdf_bytes:
            return None
        qr_pdf_path = str(self.active_path.with_name(f"{artifact_base}_qr.pdf"))
        self.client.files_upload(
            artifacts.qr_pdf_bytes,
            qr_pdf_path,
            mode=dropbox.files.WriteMode("add"),
            mute=True,
        )
        return qr_pdf_path

    def _write_markdown(self, artifact_base: str, artifacts: "InvoiceArtifacts", debug: bool) -> Optional[str]:
        if not debug:
            return None
        markdown_path = str(self.active_path.with_name(f"{artifact_base}_ocr.md"))
        self.client.files_upload(
            artifacts.pages_md.encode("utf-8"),
            markdown_path,
            mode=dropbox.files.WriteMode("add"),
            mute=True,
        )
        return markdown_path

    def _rename_failed(self) -> PurePosixPath:
        return _mark_unknown_dropbox(self.client, self.active_path)

    def _write_error_log(self, renamed: Optional[PurePosixPath], exc: Exception) -> Optional[PurePosixPath]:
        target = renamed or self.active_path
        return _write_error_log_dropbox(self.client, target, exc)


def ensure_dropbox_client(dbx=None):
    """Return an authorized Dropbox client, creating one when necessary.

    Parameters
    ----------
    dbx : dropbox.Dropbox, optional
        Existing Dropbox client. When ``None`` a new client is constructed.

    Returns
    -------
    dropbox.Dropbox
        Authorized Dropbox client ready for API calls.
    """
    if dropbox is None:
        raise RuntimeError("Dropbox SDK not installed. Install via 'pip install ocr-invoice[dropbox]'.")
    if dbx is not None:
        return dbx
    return dropbox_utils.make_dropbox_client()


def make_local_handler(input_path: str, output_dir: Optional[str]) -> LocalStorageHandler:
    """Factory helper that instantiates :class:`LocalStorageHandler`.

    Parameters
    ----------
    input_path : str
        Path to the PDF invoice.
    output_dir : str, optional
        Destination directory for generated artifacts.

    Returns
    -------
    LocalStorageHandler
        Handler bound to the provided paths.
    """

    return LocalStorageHandler(input_path=input_path, output_dir=output_dir)


def make_dropbox_handler(dropbox_path: str, client) -> DropboxStorageHandler:
    """Factory helper that instantiates :class:`DropboxStorageHandler`.

    Parameters
    ----------
    dropbox_path : str
        Path to the remote Dropbox file.
    client : dropbox.Dropbox
        Authorized Dropbox client.

    Returns
    -------
    DropboxStorageHandler
        Handler responsible for persisting artifacts back to Dropbox.
    """

    return DropboxStorageHandler(dropbox_path=dropbox_path, client=client)
