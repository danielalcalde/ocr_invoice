# Project Structure

## Automated Tests (.github/workflows/tests.yml)
- Dependency compatibility: `setup.cfg` (line 27) constrains ReportLab to 4.x on Python 3.9 because ReportLab 5 rejects that interpreter at import time. Python 3.10+ keeps the unrestricted dependency.
- The test job (line 12) uses Ubuntu 22.04 to retain Python 3.9 build availability while testing Python 3.9–3.12. Uppercase/lowercase PDF filtering cases use separate fixtures so the suite also runs on case-insensitive filesystems.

## Pipeline (ocr_invoice/pipeline.py)
- `build_epc_qr_png` (line 36) creates EPC-compliant QR PNG bytes from invoice metadata.
- `ensure_pdf_size_limit` (line 139) compresses source PDFs above 2 MB (2,000,000 bytes) before extraction. `_resolve_max_pdf_size` (line 45) reads `MAX_PDF_SIZE` at processing time so CLI-loaded `.env` settings apply; zero disables enforcement. `_compress_pdf_stream` (line 193) clones the whole document to preserve forms and metadata while optimizing content streams. Oversized results fail before source replacement.
- `process_invoice_bytes` (line 651) runs the configured extraction model and prepares QR-ready artifacts.
- `_process_with_handler` (line 696) keeps backward compatibility for legacy callers while reusing the same handler flow as `process_storage_invoice`.
- `StorageBackend` + `build_local_backend` / `build_dropbox_backend` (line 627) encapsulate handler factories and folder listings so new storage providers can plug into the same control flow.
- `process_storage_invoice` / `iter_storage_folder` (lines 752 & 888) expose storage-agnostic helpers that both local and Dropbox wrappers reuse.
- `_iter_sources` (line 860) centralizes handler orchestration so every storage backend reuses the same processing loop.
- `build_extraction_context` (line 921) normalizes OCR/LLM output, validates IBANs, and prepares display metadata for PDF embedding.

## PDF Image Compression (ocr_invoice/pdf_compression.py)
- `compress_pdf_images` (line 10) progressively recompresses embedded RGB/grayscale/CMYK images as JPEGs at quality 85/75/65 and maximum dimensions 2400/2000/1600 pixels, retaining the smallest candidate. It leaves monochrome, transparent, and inline images unchanged, preserving PDF pages, selectable text, forms, and metadata. Requires the base `pypdf[image]` dependency (Pillow).
- `_process_with_handler` (ocr_invoice/pipeline.py:735) passes the successful compressed bytes to `replace_source` before extraction. `DropboxStorageHandler.replace_source` (ocr_invoice/storage_handlers.py:332) uploads them in overwrite mode before the processed source is renamed.
- `tests/test_pdf_compression.py` covers real scan compression, resizing, form/text/metadata preservation, late `.env` loading, explicit/disabled limits, Dropbox replacement, and rejection before replacement when the limit cannot be reached.

## Extraction Models
- `ExtractionModel_OCR_LLM` (ocr_invoice/ocr_llm.py:12) uploads PDFs to Mistral OCR, joins markdown, and extracts JSON via LiteLLM.
- `ExtractionModel_VLLM` (ocr_invoice/vllm.py:70) renders PDFs to PNGs with `pypdfium2`, calls the configured vision model, and parses JSON.
- Base abstractions live in `ocr_invoice/extraction_models.py` (lines 10-35) providing the `ExtractionModel` interface and result container.

## LLM Utilities (ocr_invoice/llm.py)
- `completion_with_retries` (line 60) centralizes LiteLLM retry/fallback logic across the project.
- `parse_structured_json_response` (line 130) strips code fences/hidden thoughts before decoding JSON.
- `extract_fields_with_litellm` (line 156) exposes the prompt-driven extraction entry point used by the OCR+LLM backend.

## Storage Handlers (ocr_invoice/storage_handlers.py)
- `LocalStorageHandler` and `DropboxStorageHandler` manage artifact persistence and failure handling for their respective storage systems.
- Factory helpers `make_local_handler` / `make_dropbox_handler` and `ensure_dropbox_client` coordinate handler creation and Dropbox auth.
- `_handle_processing_failure` (line 125) unifies the rename + error-log workflow for both handlers.

## Configuration (ocr_invoice/config.py)
- Prescription dates: `EXTERNAL_ALIASES` (ocr_invoice/config.py:29) maps `date`, `Datum`, `Rezeptdatum`, and `Ausstellungsdatum` to `invoice_date` through `AppConfig.to_internal` (line 65). The default prompt (ocr_invoice/default_config.yaml:4) requests the prescription issue date in `invoice_date`, excluding the patient's date of birth. `build_new_name` (ocr_invoice/pipeline.py:556) uses that normalized date, and `_build_artifact_base` (line 810) adds the prescription suffix.
- `EXTERNAL_ALIASES` (line 26) maps common German labels (e.g., "Datum der Rechnung", "Betrag", "Verwendungszweck") to internal field names so localized inputs normalize cleanly.
- `AppConfig.map_form_fields` (line 82) normalizes POSTed PDF form values (including `field_{idx}` widgets) into internal names so both the form server and evaluation CLI share identical mapping logic.
- `load_config` (line 153) backfills missing field definitions with identity mappings and injects `EXTERNAL_ALIASES` into `external_to_internal` for tolerant field mapping.

## Normalization Pipeline (ocr_invoice/pipeline.py)
- `NORMALIZATION_PIPELINE` (line 335) lists ordered normalization functions such as IBAN formatting, amount parsing, date normalization, and reason lowercasing.
- `apply_normalization_pipeline` (line 310) iterates the pipeline on extracted data, collecting artifacts (e.g., validated IBAN, parsed amount) for downstream steps; it now runs inline inside `build_extraction_context` (no extra helper wrappers).
- `build_extraction_context` also now handles OCR fallback, extraction resolution, and external mapping directly, reducing one-off helper functions.

## Storage Processing (ocr_invoice/pipeline.py)
- `process_storage_invoice` (line 752) delegates to `_process_with_handler` for handler I/O, size enforcement, extraction, and result emission.
- `_process_with_handler` (line 696) replaces the older `_process_source` helper and is the single place that orchestrates handler reads/writes plus extraction.
- Legacy single-invoice helpers remain removed; use `process_storage_invoice` with `build_local_backend`/`build_dropbox_backend` for new code.

## CLI Entrypoints
- `ocr_invoice/cli.py:178` defines the `ocr-invoice` command, including the `--extraction-backend` and `--vision-*` switches for selecting OCR+LLM or VLLM flows.
- `ocr_invoice/workflow_eval.py:468` powers `ocr-invoice-eval`, mirroring the same extraction-backend flags so evaluation matches production behavior.
- `ocr_invoice/dropbox_login.py:116` backs `ocr-invoice-dropboxlogin`, an interactive helper that exchanges Dropbox OAuth codes for access/refresh tokens and persists them in `.env`.
- Shell helpers `workflow_test.sh` and `workflow_test_vllm.sh` demonstrate quick local/evaluation loops for text and vision pipelines respectively.

## Evaluation Workflow (ocr_invoice/workflow_eval.py)
- `main` (line 405) loads API credentials from `--env-file` (with `~` expansion and file validation), or discovers `.env` from the working directory, before building the extraction model. Existing environment variables take precedence over file values.
- `compare_pdf_values` (line 318) re-runs extraction on original invoices and compares them with editable QR PDF fields.
- `evaluate_directory` (line 283) iterates matching PDFs, writes JSONL reports, and aggregates accuracy statistics for IBAN/amount/date/reference fields.
- `main` (line 403) now mirrors the primary CLI by accepting `--config`, loading custom YAML prompts via `load_config`, and passing the resulting `AppConfig` through to `evaluate_directory` plus extraction models.

## Form Submit Helper (form_submit_server/app.py)
- `handle_submit` (line 22) ingests PDF form payloads, logs them for debugging, and returns a minimal FDF success response.
- `handle_redirect` (line 73) regenerates the payment QR PNG for a given token so the redirect endpoint mirrors the PDF payload.
- `main` (line 91) exposes the Flask app via `python -m form_submit_server` and is used by the Docker entrypoint.
- Container assets live in `form_submit_server/Dockerfile` and `form_submit_server/docker-compose.yaml` to build/run the helper server in Docker.

## Shared Utilities
- `extraction_model_factory.build_extraction_model` (ocr_invoice/extraction_model_factory.py:10) builds either the OCR+LLM or VLLM backend from CLI arguments so every entry point stays consistent.
- `cli_shared.add_extraction_model_args` / `resolve_extraction_model_from_args` (ocr_invoice/cli_shared.py:11 & 71) ensure all CLIs expose the same vision arguments and reuse the identical factory wiring.
- `pdf_filters.should_process_pdf_path` (ocr_invoice/pdf_filters.py:39) applies the same “is this PDF pending?” predicate to both filesystem and Dropbox listings.
