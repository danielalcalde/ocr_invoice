from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

try:  # pragma: no cover - optional dependency
    import dropbox  # type: ignore
    from dropbox.files import FileMetadata, FolderMetadata  # type: ignore
except ImportError:  # pragma: no cover
    dropbox = None  # type: ignore
    FileMetadata = None  # type: ignore
    FolderMetadata = None  # type: ignore

from .pdf_filters import should_process_pdf_name


def make_dropbox_client():
    if dropbox is None:
        raise RuntimeError("Dropbox SDK not installed. Install via 'pip install ocr-invoice[dropbox]'.")
    app_key = os.getenv("DROPBOX_KEY")
    app_secret = os.getenv("DROPBOX_SECRET")
    refresh_token = os.getenv("DROPBOX_REFRESH_TOKEN")
    if not refresh_token:
        raise RuntimeError("Run 'ocr-invoice-dropboxlogin' to obtain and store a refresh token.")
    return dropbox.Dropbox(
        app_key=app_key,
        app_secret=app_secret,
        oauth2_refresh_token=refresh_token,
    )


def normalize_dropbox_path(path: str) -> str:
    if not path:
        return ""
    trimmed = path.rstrip("/")
    if trimmed == "/":
        return ""
    return trimmed


def _stream_dropbox_entries(dbx, folder_path: str, recursive: bool) -> Iterator[object]:
    path_arg = folder_path or ""
    result = dbx.files_list_folder(path_arg, recursive=recursive)
    for entry in getattr(result, "entries", []) or []:
        yield entry
    while getattr(result, "has_more", False):
        result = dbx.files_list_folder_continue(result.cursor)
        for entry in getattr(result, "entries", []) or []:
            yield entry


def is_dropbox_file(entry) -> bool:
    if FileMetadata is not None and isinstance(entry, FileMetadata):
        return True
    if FolderMetadata is not None and isinstance(entry, FolderMetadata):
        return False
    tag = getattr(entry, ".tag", None) or getattr(entry, "tag", None)
    if tag:
        return tag == "file"
    return hasattr(entry, "name") and hasattr(entry, "path_lower") and not getattr(entry, "_is_folder", False)


def filter_dropbox_candidates(entries: Iterable[object]) -> Tuple[List[str], int]:
    folder_files: Dict[str, set[str]] = defaultdict(set)
    directory_files: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    total_pdfs = 0
    for entry in entries:
        if not is_dropbox_file(entry):
            continue
        path_lower = getattr(entry, "path_lower", None)
        name = getattr(entry, "name", None)
        if not path_lower or not name:
            continue
        lower = name.lower()
        if not lower.endswith(".pdf"):
            continue
        total_pdfs += 1
        directory = str(Path(path_lower).parent)
        folder_files[directory].add(lower)
        display_path = getattr(entry, "path_display", None) or path_lower or name
        directory_files[directory].append((name, display_path))

    candidates: List[str] = []
    for directory, files in directory_files.items():
        bucket = folder_files[directory]

        def _sibling_exists(candidate: str, *, bucket=bucket):
            return candidate.lower() in bucket

        for name, display_path in files:
            if not should_process_pdf_name(name, _sibling_exists):
                continue
            candidates.append(display_path)
    skipped = total_pdfs - len(candidates)
    return candidates, skipped


def dropbox_path_is_folder(dbx, path: str) -> bool:
    normalized = normalize_dropbox_path(path)
    if not normalized:
        return True
    metadata = None
    for _ in range(3):
        try:
            metadata = dbx.files_get_metadata(normalized)
            break;
        except Exception:
            time.sleep(1)
    if metadata is None:
        metadata = dbx.files_get_metadata(normalized) # last resort
    
    if FolderMetadata is not None and isinstance(metadata, FolderMetadata):
        return True
    tag = getattr(metadata, ".tag", None) or getattr(metadata, "tag", None)
    return tag == "folder"


def list_dropbox_candidates(
    dbx,
    folder_path: str,
    *,
    recursive: bool,
) -> Tuple[List[str], int]:
    normalized = normalize_dropbox_path(folder_path)
    entries = _stream_dropbox_entries(dbx, normalized, recursive)
    return filter_dropbox_candidates(entries)
