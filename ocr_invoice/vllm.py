from __future__ import annotations

import base64
import os
import tempfile
from dataclasses import dataclass
from io import BytesIO
from typing import List, Optional

from .config import AppConfig
from .extraction_models import ExtractionModel, ExtractionResult
from .llm import RetryCallback, completion_with_retries, parse_structured_json_response


@dataclass
class _VisionPage:
    index: int
    width: int
    height: int
    data_url: str


def _require_pdfium():
    try:
        import pypdfium2 as pdfium  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "ExtractionModel_VLLM requires the optional dependency 'pypdfium2' (and Pillow). "
            "Install them via 'pip install pypdfium2 Pillow'."
        ) from exc
    return pdfium


def _render_pdf_pages(original_bytes: bytes, dpi: int, max_pages: Optional[int]) -> List[_VisionPage]:
    pdfium = _require_pdfium()
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(original_bytes)
            tmp.flush()
            temp_path = tmp.name
        pdf_doc = pdfium.PdfDocument(temp_path)
        try:
            page_total = len(pdf_doc)
            if max_pages is not None and max_pages > 0:
                limit = min(page_total, max_pages)
            else:
                limit = page_total
            scale = max(float(dpi), 36.0) / 72.0
            rendered: List[_VisionPage] = []
            for idx in range(limit):
                page = pdf_doc[idx]
                render_job = page.render(scale=scale)
                pil_image = render_job.to_pil()
                width, height = pil_image.size
                buffer = BytesIO()
                pil_image.save(buffer, format="PNG")
                data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
                rendered.append(_VisionPage(index=idx + 1, width=width, height=height, data_url=data_url))
            return rendered
        finally:
            if hasattr(pdf_doc, "close"):
                pdf_doc.close()  # type: ignore[attr-defined]
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@dataclass
class ExtractionModel_VLLM(ExtractionModel):
    """Vision-first extraction strategy that feeds rendered pages to an LLM."""

    model: str
    user_prompt: Optional[str] = None
    system_prompt: Optional[str] = None
    image_dpi: int = 144
    max_pages: Optional[int] = None
    image_detail: str = "high"
    max_rate_limit_retries: int = 3
    retry_callback: Optional[RetryCallback] = None

    def run(
        self,
        *,
        filename: str,
        original_bytes: bytes,
        config: AppConfig,
    ) -> ExtractionResult:
        """Execute the vision-LMM pipeline on the provided PDF.

        Parameters
        ----------
        filename : str
            Name of the PDF being analyzed (only for logging).
        original_bytes : bytes
            Raw bytes that are rendered into PNGs with ``pypdfium2``.
        config : AppConfig
            Provides the default system prompt when none is supplied.

        Returns
        -------
        ExtractionResult
            Summary markdown (diagnostic text) and structured JSON output.
        """

        del filename
        pages = _render_pdf_pages(original_bytes, dpi=self.image_dpi, max_pages=self.max_pages)
        if not pages:
            raise ValueError("Vision extraction received no renderable PDF pages.")
        user_prompt = (
            self.user_prompt
            or "Analyze the attached invoice images and respond with JSON as defined by the system prompt."
        )
        system_prompt = self.system_prompt or config.prompt
        content = [{"type": "text", "text": user_prompt}]
        for page in pages:
            content.append({"type": "image_url", "image_url": {"url": page.data_url, "detail": self.image_detail}})
        response = completion_with_retries(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            model=self.model,
            max_rate_limit_retries=self.max_rate_limit_retries,
            retry_callback=self.retry_callback,
        )
        raw_text = response["choices"][0]["message"]["content"].strip()
        extracted = parse_structured_json_response(raw_text)
        summary_lines = [
            f"Vision extraction executed with {self.model}.",
            f"Processed {len(pages)} page(s) at ~{self.image_dpi} DPI.",
        ]
        for page in pages:
            summary_lines.append(f"Page {page.index}: {page.width}x{page.height}px")
        pages_md = "\n".join(summary_lines)
        return ExtractionResult(pages_md=pages_md, extracted=extracted)
