from __future__ import annotations

import pytest

from ocr_invoice.config import AppConfig, FieldDefinition


@pytest.fixture
def sample_config() -> AppConfig:
    fields = {
        "recipient": FieldDefinition(internal="recipient", external="Recipient"),
        "IBAN": FieldDefinition(internal="IBAN", external="IBAN"),
        "amount": FieldDefinition(internal="amount", external="Amount"),
    }
    order = list(fields.keys())
    external_to_internal = {definition.external: name for name, definition in fields.items()}
    return AppConfig(
        prompt="Describe fields as JSON",
        fields=fields,
        order=order,
        external_to_internal=external_to_internal,
    )


def test_map_form_fields_matches_external_labels_case_insensitively(sample_config: AppConfig) -> None:
    payload = {
        "recipient": "Clinic",
        "AMOUNT": "15,00",
        "IBAN": "de44500105175407324931",
    }
    mapped = sample_config.map_form_fields(payload)
    assert mapped["recipient"] == "Clinic"
    assert mapped["amount"] == "15,00"
    assert mapped["IBAN"].startswith("de44")


def test_map_form_fields_handles_trailing_colons(sample_config: AppConfig) -> None:
    payload = {"Recipient:": "Lab", "Amount": "42"}
    mapped = sample_config.map_form_fields(payload)
    assert mapped == {"recipient": "Lab", "amount": "42"}


def test_map_form_fields_prioritizes_field_indices(sample_config: AppConfig) -> None:
    payload = {
        "Recipient": "Old",
        "field_0": "New",
        "IBAN": "DE44",
        "field_2": "99.99",
    }
    mapped = sample_config.map_form_fields(payload)
    assert mapped["recipient"] == "New"
    assert mapped["amount"] == "99.99"
