from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Dict, List


class OCRProvider(ABC):
    """Abstract provider for transforming documents into markdown pages."""

    @abstractmethod
    def ocr_markdown_pages(self, file_bytes: bytes, filename: str) -> Dict:
        """Return structure like {'pages': [{'markdown': '...'}, ...]}."""
        raise NotImplementedError


class MistralOCRProvider(OCRProvider):
    """OCR provider backed by the Mistral API."""

    def __init__(self, model: str = "mistral-ocr-latest", server: str | None = "eu"):
        from mistralai import Mistral  # lazy import to keep base import light

        api_key = os.getenv("MISTRAL_API_KEY")
        if not api_key:
            raise RuntimeError("Set MISTRAL_API_KEY (in env or .env)")
        self.client = Mistral(api_key=api_key, server=server) if server else Mistral(api_key=api_key)
        self.model = model

    def ocr_markdown_pages(self, file_bytes: bytes, filename: str) -> Dict:
        upload = self.client.files.upload(
            file={"file_name": filename, "content": file_bytes},
            purpose="ocr",
        )
        signed = self.client.files.get_signed_url(file_id=upload.id)
        ocr_resp = self.client.ocr.process(
            model=self.model,
            document={"type": "document_url", "document_url": signed.url},
            include_image_base64=True,
        )
        pages: List[Dict[str, str]] = []
        for page in getattr(ocr_resp, "pages", []):
            markdown = getattr(page, "markdown", None) or getattr(page, "text", "") or ""
            pages.append({"markdown": markdown})
        return {"pages": pages}


def make_ocr(name: str, **kwargs) -> OCRProvider:
    """Instantiate an :class:`OCRProvider` by name.

    Parameters
    ----------
    name : str
        Provider alias (currently ``"mistral"``).
    **kwargs
        Extra keyword arguments forwarded to the provider constructor.

    Returns
    -------
    OCRProvider
        Configured OCR provider instance.
    """

    if (name or "").lower() in ("mistral", "mistralai"):
        return MistralOCRProvider(**kwargs)
    raise ValueError(f"Unknown OCR provider: {name}")


def join_pages_markdown(ocr_result: Dict) -> str:
    """Flatten OCR output into a single markdown string.

    Parameters
    ----------
    ocr_result : dict
        Payload returned by :meth:`OCRProvider.ocr_markdown_pages`.

    Returns
    -------
    str
        Combined markdown separated by ``---``.
    """

    return "\n---\n".join(page.get("markdown", "") for page in ocr_result.get("pages", []))
