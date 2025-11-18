from __future__ import annotations

from typing import Optional

from .extraction_models import ExtractionModel
from .ocr_llm import ExtractionModel_OCR_LLM
from .vllm import ExtractionModel_VLLM


def build_extraction_model(
    *,
    backend: str,
    ocr_name: str,
    mistral_ocr_model: str,
    llm_model: str,
    vision_model: Optional[str] = None,
    vision_user_prompt: Optional[str] = None,
    vision_system_prompt: Optional[str] = None,
    vision_dpi: Optional[int] = None,
    vision_max_pages: Optional[int] = None,
    vision_image_detail: Optional[str] = None,
    vision_rate_limit_retries: Optional[int] = None,
) -> ExtractionModel:
    backend_key = (backend or "ocr-llm").lower()
    if backend_key == "vllm":
        return ExtractionModel_VLLM(
            model=vision_model or "openrouter/qwen-2.5-vl-72b-instruct",
            user_prompt=vision_user_prompt,
            system_prompt=vision_system_prompt,
            image_dpi=vision_dpi or 144,
            max_pages=vision_max_pages,
            image_detail=vision_image_detail or "high",
            max_rate_limit_retries=vision_rate_limit_retries or 3,
        )
    return ExtractionModel_OCR_LLM(
        ocr_name=ocr_name,
        mistral_ocr_model=mistral_ocr_model,
        llm_model=llm_model,
    )
