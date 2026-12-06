"""Residual audit properties: usage exception contract and protocol fields."""

from __future__ import annotations

from pathlib import Path

import pytest

from harnessmm.evaluation.deployment_token_accounting import usage_fields
from scripts import run_searchqa_residual_meta_campaign as searchqa


def test_usage_fields_keeps_runtime_error_for_inconsistent_totals():
    assert usage_fields(
        {"usage": {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17}}
    ) == (10, 7, 17)
    with pytest.raises(RuntimeError):
        usage_fields(
            {"usage": {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 18}}
        )


def test_load_protocol_rejects_missing_provenance_digest(tmp_path):
    protocol = {
        "schema_version": searchqa.PROTOCOL_SCHEMA,
        "execution": {"runner_sha256": searchqa.file_sha256(Path(searchqa.__file__))},
        "response_matrix": {"prompts": {}},
        "partition": {"splits": {}},
    }
    protocol["canonical_sha256"] = searchqa.canonical_hash(protocol)
    searchqa.write_json(tmp_path / "protocol.json", protocol)
    with pytest.raises(RuntimeError, match="provenance"):
        searchqa.load_protocol(tmp_path)


def test_gitattributes_pins_text_to_lf():
    attributes = (Path(__file__).resolve().parents[1] / ".gitattributes").read_text(
        encoding="utf-8"
    )
    assert "* text=auto eol=lf" in attributes
