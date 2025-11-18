"""Shared helpers for CLI argument parsing and extraction model wiring."""

from __future__ import annotations

from argparse import ArgumentParser, Namespace

from .extraction_model_factory import build_extraction_model
from .extraction_models import ExtractionModel


def add_extraction_model_args(parser: ArgumentParser) -> ArgumentParser:
    """Attach shared extraction/vision arguments to ``parser``.

    Parameters
    ----------
    parser : ArgumentParser
        Parser being configured by the caller.

    Returns
    -------
    ArgumentParser
        The same parser instance for fluent-style chaining.
    """

    parser.add_argument(
        "--extraction-backend",
        choices=["ocr-llm", "vllm"],
        default="ocr-llm",
        help="Extraction strategy to run (default: OCR text + LLM).",
    )
    parser.add_argument(
        "--vision-model",
        default="openrouter/qwen-2.5-vl-72b-instruct",
        help="Vision LLM identifier when --extraction-backend=vllm.",
    )
    parser.add_argument(
        "--vision-user-prompt",
        help="Optional user prompt override for --extraction-backend=vllm.",
    )
    parser.add_argument(
        "--vision-system-prompt",
        help="Optional system prompt override for --extraction-backend=vllm.",
    )
    parser.add_argument(
        "--vision-dpi",
        type=int,
        default=144,
        help="Rendered DPI for PDF pages with --extraction-backend=vllm (default: 144).",
    )
    parser.add_argument(
        "--vision-max-pages",
        type=int,
        default=None,
        help="Limit the number of rendered pages with --extraction-backend=vllm (default: all).",
    )
    parser.add_argument(
        "--vision-image-detail",
        choices=["auto", "high", "low"],
        default="high",
        help="Image detail hint passed to the vision model (default: high).",
    )
    parser.add_argument(
        "--vision-rate-limit-retries",
        type=int,
        default=3,
        help="Max retries for rate limits when using --extraction-backend=vllm.",
    )
    return parser


def resolve_extraction_model_from_args(
    args: Namespace,
    *,
    llm_model_attr: str = "model",
) -> ExtractionModel:
    """Build an :class:`ExtractionModel` using parsed CLI ``args``.

    Parameters
    ----------
    args : Namespace
        Parsed command-line arguments containing extraction settings.
    llm_model_attr : str, default "model"
        Attribute name on ``args`` providing the text LLM identifier.

    Returns
    -------
    ExtractionModel
        Instance configured according to the provided arguments.
    """

    llm_model = getattr(args, llm_model_attr)
    return build_extraction_model(
        backend=getattr(args, "extraction_backend"),
        ocr_name=getattr(args, "ocr"),
        mistral_ocr_model=getattr(args, "mistral_ocr_model"),
        llm_model=llm_model,
        vision_model=getattr(args, "vision_model", None),
        vision_user_prompt=getattr(args, "vision_user_prompt", None),
        vision_system_prompt=getattr(args, "vision_system_prompt", None),
        vision_dpi=getattr(args, "vision_dpi", None),
        vision_max_pages=getattr(args, "vision_max_pages", None),
        vision_image_detail=getattr(args, "vision_image_detail", None),
        vision_rate_limit_retries=getattr(args, "vision_rate_limit_retries", None),
    )

