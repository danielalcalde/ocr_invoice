from __future__ import annotations

import pytest

from ocr_invoice.ocr import join_pages_markdown, make_ocr


def test_join_pages_markdown_concatenates_with_separator():
    data = {"pages": [{"markdown": "First"}, {"markdown": "Second"}]}
    assert join_pages_markdown(data) == "First\n---\nSecond"


def test_join_pages_markdown_handles_missing_keys():
    assert join_pages_markdown({"pages": [{}, {"markdown": "Second"}]}) == "\n---\nSecond"


def test_make_ocr_unknown_provider():
    with pytest.raises(ValueError):
        make_ocr("unknown")
