from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from .cli_shared import add_extraction_model_args, resolve_extraction_model_from_args
from .config import AppConfig, get_default_config, load_config
from .dropbox_utils import (
    dropbox_path_is_folder,
    make_dropbox_client,
)
from .extraction_models import ExtractionModel
from .ocr_llm import ExtractionModel_OCR_LLM
from .pipeline import (
    JobStream,
    build_dropbox_backend,
    build_local_backend,
    iter_storage_folder,
    process_storage_invoice,
)


def _drain_job_stream(job_stream: JobStream, *, label: str) -> int:
    processed = 0
    total_display = str(job_stream.total if job_stream.total > 0 else "?")
    for idx, status in enumerate(job_stream.iterator, start=1):
        print(f"[{idx}/{total_display}] Processing {status.path}")
        if status.success:
            processed += 1
        else:
            print(f"Failed to process {status.path}: {status.error}", file=sys.stderr)
    print(f"Processed {processed}/{total_display} {label} (skipped {job_stream.skipped}).")
    return processed


def process_folder(
    folder: Path,
    *,
    recursive: bool,
    extraction_model: ExtractionModel | None = None,
    verbose: bool,
    debug: bool,
    storage: str,
    output_dir: str | None,
    config: AppConfig | None = None,
) -> None:
    """Process every eligible PDF inside ``folder`` using local storage.

    Parameters
    ----------
    folder : Path
        Folder whose PDFs should be ingested.
    recursive : bool
        Recurse into child directories when ``True``.
    extraction_model : ExtractionModel
        Strategy that extracts structured data from every invoice.
    verbose, debug : bool
        Control log verbosity and whether outputs are written to disk.
    storage : str
        Storage backend name (must be ``"local"``).
    output_dir : str, optional
        Destination directory for generated PDF artifacts.
    config : AppConfig, optional
        Application configuration.
    """
    cfg = config or get_default_config()
    if storage.lower() != "local":
        raise ValueError("process_folder currently supports only local storage.")
    if not folder.exists():
        raise FileNotFoundError(f"Input directory not found: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"{folder} is not a directory")
    backend = build_local_backend(output_dir=output_dir)
    job_stream = iter_storage_folder(
        folder,
        backend=backend,
        recursive=recursive,
        extraction_model=extraction_model or ExtractionModel_OCR_LLM(),
        verbose=verbose,
        debug=debug,
        config=cfg,
    )
    if job_stream.total == 0:
        print(f"No pending PDFs found in {folder} (skipped {job_stream.skipped}).")
        return
    _drain_job_stream(job_stream, label="PDFs")


def main() -> None:
    """CLI entry point for invoice processing.

    Returns
    -------
    None
        This function invokes :func:`argparse.ArgumentParser.parse_args` and
        exits via :func:`sys.exit` on completion.
    """

    parser = argparse.ArgumentParser(description="Bill processing (reads .env for keys)")
    parser.add_argument("target", help="Path to a file or directory (local path or Dropbox path)")
    parser.add_argument("--ocr", default="mistral", help="OCR provider (mistral)")
    parser.add_argument("--mistral-ocr-model", default="mistral-ocr-latest", help="Mistral OCR model")
    parser.add_argument("--model", default="groq/llama-3.3-70b-versatile", help="LiteLLM model alias")
    add_extraction_model_args(parser)
    parser.add_argument("--env-file", default=".env", help="Path to .env file (default: .env)")
    parser.add_argument("--verbose", action="store_true", help="Print intermediate extraction details")
    parser.add_argument("--debug", action="store_true", help="Skip renaming original and upload OCR markdown")
    parser.add_argument(
        "--storage",
        choices=["dropbox", "local"],
        default="dropbox",
        help="Storage backend to use (default: dropbox)",
    )
    parser.add_argument(
        "--output-dir",
        help="Destination directory for generated files when using local storage (default: alongside input file)",
    )
    parser.add_argument("--recursive", action="store_true", help="Recursively scan folders.")
    parser.add_argument(
        "--config",
        help="Path to a YAML config file (default: bundled config).",
    )
    args = parser.parse_args()

    if args.env_file == ".env":
        load_dotenv(find_dotenv(usecwd=True), override=False)
    else:
        load_dotenv(args.env_file, override=False)

    app_config = load_config(args.config)
    extraction_model = resolve_extraction_model_from_args(args)
    dbx_client = None

    path_arg = args.target
    if args.storage == "local":
        backend = build_local_backend(output_dir=args.output_dir)
        candidate = Path(path_arg).expanduser().resolve()
        if candidate.is_dir():
            job_stream = iter_storage_folder(
                candidate,
                backend=backend,
                recursive=args.recursive,
                extraction_model=extraction_model,
                verbose=args.verbose,
                debug=args.debug,
                config=app_config,
            )
            if job_stream.total == 0:
                print(f"No pending PDFs found in {candidate} (skipped {job_stream.skipped}).")
                return
            _drain_job_stream(job_stream, label="PDFs")
        else:
            process_storage_invoice(
                str(candidate),
                backend=backend,
                extraction_model=extraction_model,
                verbose=args.verbose,
                debug=args.debug,
                config=app_config,
            )
        return

    dbx_client = make_dropbox_client()
    backend = build_dropbox_backend(client=dbx_client)
    if dropbox_path_is_folder(dbx_client, path_arg):
        try:
            job_stream = iter_storage_folder(
                path_arg,
                backend=backend,
                recursive=args.recursive,
                extraction_model=extraction_model,
                verbose=args.verbose,
                debug=args.debug,
                config=app_config,
            )
        except Exception as exc:  # pragma: no cover
            print(f"Failed to list Dropbox folder '{path_arg}': {exc}", file=sys.stderr)
            return
        _drain_job_stream(job_stream, label="Dropbox PDFs")
        return

    process_storage_invoice(
        path_arg,
        backend=backend,
        extraction_model=extraction_model,
        verbose=args.verbose,
        debug=args.debug,
        config=app_config,
    )


if __name__ == "__main__":
    main()
