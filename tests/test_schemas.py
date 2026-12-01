"""Unit tests for Pydantic request/response schemas and payload validation."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from serving.schemas import TransactionRequest


def _valid_payload() -> dict[str, object]:
    payload: dict[str, object] = {
        "transaction_id": "TXN-TEST-001",
        "Time": 152000.0,
        "Amount": 49.95,
    }
    for i in range(1, 29):
        payload[f"V{i}"] = 0.05 * ((i % 5) - 2)
    return payload


def test_valid_transaction_request() -> None:
    req = TransactionRequest(**_valid_payload())
    assert req.transaction_id == "TXN-TEST-001"
    assert req.Amount == 49.95


def test_missing_required_field_rejected() -> None:
    payload = _valid_payload()
    del payload["Amount"]
    with pytest.raises(ValidationError):
        TransactionRequest(**payload)


def test_negative_amount_rejected() -> None:
    payload = _valid_payload()
    payload["Amount"] = -10.0
    with pytest.raises(ValidationError):
        TransactionRequest(**payload)


def test_negative_time_rejected() -> None:
    payload = _valid_payload()
    payload["Time"] = -1.0
    with pytest.raises(ValidationError):
        TransactionRequest(**payload)


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_non_finite_values_rejected(bad_val: float) -> None:
    payload = _valid_payload()
    payload["V14"] = bad_val
    with pytest.raises(ValidationError):
        TransactionRequest(**payload)


def test_extra_unknown_field_rejected() -> None:
    payload = _valid_payload()
    payload["unexpected_col"] = 123
    with pytest.raises(ValidationError):
        TransactionRequest(**payload)
