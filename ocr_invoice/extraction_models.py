from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict

from .config import AppConfig


@dataclass
class ExtractionResult:
    """Container for markdown pages and structured extraction payload."""

    pages_md: str
    extracted: Dict[str, object]


class ExtractionModel(ABC):
    """Abstract base for invoice extraction strategies."""

    @abstractmethod
    def run(
        self,
        *,
        filename: str,
        original_bytes: bytes,
        config: AppConfig,
    ) -> ExtractionResult:
        """Execute the extraction strategy for a single file.

        Parameters
        ----------
        filename : str
            Name of the source PDF.
        original_bytes : bytes
            Binary contents of the PDF.
        config : AppConfig
            Active application configuration.

        Returns
        -------
        ExtractionResult
            Markdown representation of every page and the structured fields.
        """

        raise NotImplementedError
