from __future__ import annotations

from dataclasses import dataclass

from .config import AppConfig
from .extraction_models import ExtractionModel, ExtractionResult
from .llm import extract_fields_with_litellm
from .ocr import join_pages_markdown, make_ocr


@dataclass
class ExtractionModel_OCR_LLM(ExtractionModel):
    """Standard OCR + text-only LLM extraction strategy."""

    ocr_name: str = "mistral"
    mistral_ocr_model: str = "mistral-ocr-latest"
    llm_model: str = "groq/llama-3.3-70b-versatile"

    def run(
        self,
        *,
        filename: str,
        original_bytes: bytes,
        config: AppConfig,
    ) -> ExtractionResult:
        """Execute OCR and text LLM extraction.

        Parameters
        ----------
        filename : str
            Name of the PDF being processed.
        original_bytes : bytes
            Raw PDF bytes forwarded to the OCR provider.
        config : AppConfig
            Application configuration supplying the extraction prompt.

        Returns
        -------
        ExtractionResult
            Markdown pages plus the structured JSON parsed from the LLM output.
        """

        ocr_provider = make_ocr(self.ocr_name, model=self.mistral_ocr_model)
        ocr_result = ocr_provider.ocr_markdown_pages(original_bytes, filename)
        pages_md = join_pages_markdown(ocr_result)
        extracted = extract_fields_with_litellm(pages_md, model=self.llm_model, prompt=config.prompt)
        return ExtractionResult(pages_md=pages_md, extracted=extracted)
