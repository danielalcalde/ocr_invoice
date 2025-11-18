from __future__ import annotations

from pathlib import Path
from typing import Callable


PROCESSED_SUFFIXES = ("_qr.pdf", "_prescription.pdf", "_bill.pdf", "_unknown.pdf")


def _has_processed_suffix(filename: str) -> bool:
    lower_name = filename.casefold()
    return any(lower_name.endswith(suffix) for suffix in PROCESSED_SUFFIXES)


def should_process_pdf_name(filename: str, sibling_exists: Callable[[str], bool]) -> bool:
    """Return ``True`` if ``filename`` should be ingested.

    Parameters
    ----------
    filename : str
        Candidate file name (no directory information required).
    sibling_exists : Callable[[str], bool]
        Callback that returns ``True`` when a sibling with the provided file
        name already exists (case-sensitive).
    """

    lower_name = filename.casefold()
    if not lower_name.endswith(".pdf"):
        return False
    if _has_processed_suffix(filename):
        return False
    stem = Path(filename).stem
    for candidate in {f"{stem}_qr.pdf", f"{stem}_qr.PDF"}:
        if sibling_exists(candidate):
            return False
    return True


def should_process_pdf_path(path: Path) -> bool:
    """Return ``True`` when the on-disk ``path`` is a fresh invoice PDF."""

    if not path.is_file():
        return False
    parent = path.parent

    def _sibling_exists_casefold(candidate: str) -> bool:
        try:
            target_lower = candidate.casefold()
        except AttributeError:
            return False
        try:
            for child in parent.iterdir():
                try:
                    if child.name.casefold() == target_lower:
                        return True
                except Exception:
                    continue
        except Exception:
            return False
        return False

    return should_process_pdf_name(path.name, _sibling_exists_casefold)
