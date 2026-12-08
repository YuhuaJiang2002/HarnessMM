"""Independent SearchQA integrity properties without model or provider calls."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from harnessmm.learning.residual_meta_harness import canonical_hash


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_searchqa_residual_meta_campaign.py"


def campaign():
    spec = importlib.util.spec_from_file_location(
        "audit_searchqa_remediation", SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def test_truncation_preserves_boundaries_and_reports_incompleteness():
    module = campaign()
    context = "first document[DOC]second document[DOC]third document"
    result = module.truncate_context_result(context, max_chars=40)
    assert result["status"] == "TRUNCATED"
    assert result["marker_included"] is True
    assert result["partial_document_index"] == 1
    assert result["documents_omitted"] == 1
    assert result["text"].startswith("first document[DOC]second")
    assert result["text"].endswith("[truncated]")
    assert context[: len(result["text"])].startswith("first document[DOC]")


def test_truncation_with_no_room_for_marker_still_reports_incomplete():
    module = campaign()
    result = module.truncate_context_result("oversized document", max_chars=5)
    assert result["status"] == "TRUNCATED"
    assert result["marker_included"] is False
    assert result["omitted_characters"] > 0
    assert len(result["text"]) == 5


def test_wholly_omitted_later_documents_are_explicit():
    module = campaign()
    context = "A" * 10 + "[DOC]" + "B" * 10 + "[DOC]" + "C" * 10
    result = module.truncate_context_result(context, max_chars=35)
    assert result["documents_total"] == 3
    assert result["documents_included"] == 2
    assert result["documents_omitted"] == 1
    assert result["omitted_document_indices"] == [2]


def test_partition_members_are_bound_by_the_frozen_protocol(tmp_path):
    module = campaign()
    provenance = Path(module.source_provenance.__file__)
    snapshot = tmp_path / "source_snapshot" / "harnessmm" / provenance.name
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(provenance.read_bytes())
    protocol = {
        "schema_version": module.PROTOCOL_SCHEMA,
        "execution": {
            "runner_sha256": module.file_sha256(SCRIPT),
            "provenance_source_sha256": module.file_sha256(snapshot),
        },
        "response_matrix": {"prompts": {}},
        "partition": {
            "splits": {
                "discovery": {"count": 1, "ids_sha256": "0" * 64},
                "calibration": {"count": 1, "ids_sha256": "1" * 64},
            }
        },
    }
    protocol["canonical_sha256"] = canonical_hash(protocol)
    write_json(tmp_path / "protocol.json", protocol)
    write_json(
        tmp_path / "partitions" / "discovery-ids.json",
        ["tampered-after-freeze"],
    )
    write_json(
        tmp_path / "partitions" / "calibration-ids.json",
        ["calibration-task"],
    )
    with pytest.raises(RuntimeError):
        module.load_protocol(tmp_path)


def test_response_log_must_match_the_frozen_summary_digest(tmp_path):
    module = campaign()
    split, variant = "discovery", "no_skill"
    log = tmp_path / "responses" / split / f"{variant}.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps({"id": "t1", "ok": True}) + "\n", encoding="utf-8")
    summary = {
        "status": "COMPLETE",
        "expected_rows": 1,
        "valid_rows": 1,
        "failed_rows": 0,
        "response_log_sha256": "0" * 64,
        "usage_status": "KNOWN",
    }
    summary["canonical_sha256"] = canonical_hash(summary)
    write_json(tmp_path / "responses" / split / f"{variant}.summary.json", summary)
    with pytest.raises(RuntimeError):
        module._response_map(tmp_path, split, variant)


def test_matrix_digest_is_checked_when_consumed(tmp_path):
    module = campaign()
    path = tmp_path / "matrix.jsonl"
    path.write_text(json.dumps({"id": "t1", "arms": {}}) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        module.read_matrix(path, expected_sha256="0" * 64)


def test_failed_request_records_unknown_usage(monkeypatch):
    module = campaign()

    def offline(*args, **kwargs):
        raise module.URLError("offline")

    monkeypatch.setattr(module, "urlopen", offline)
    row = module.request_one(
        endpoint="http://127.0.0.1:1",
        model_id="audit-model",
        expected_model_id="audit-model",
        prompt="public prompt",
        item={"id": "audit-task", "question": "q", "context": "[DOC] evidence"},
        variant="no_skill",
        endpoint_slot=0,
        seed=1,
        max_tokens=8,
        retries=0,
    )
    assert row["ok"] is False
    assert row["usage_status"] == "UNKNOWN"
    assert row["usage"]["total_tokens"] is None
    assert row["attempts"][0]["usage_status"] == "UNKNOWN"


def test_missing_success_usage_remains_unknown(monkeypatch):
    module = campaign()

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "model": "audit-model",
                    "choices": [
                        {
                            "message": {"content": "answer"},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode()

    monkeypatch.setattr(module, "urlopen", lambda *args, **kwargs: Response())
    row = module.request_one(
        endpoint="http://127.0.0.1:1",
        model_id="audit-model",
        expected_model_id="audit-model",
        prompt="public prompt",
        item={"id": "audit-task", "question": "q", "context": "[DOC] evidence"},
        variant="no_skill",
        endpoint_slot=0,
        seed=1,
        max_tokens=8,
        retries=0,
    )
    assert row["ok"] is True
    assert row["usage_status"] == "UNKNOWN"
    assert row["usage"]["total_tokens"] is None


def test_model_identity_failure_retains_billable_known_usage(monkeypatch):
    module = campaign()

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "model": "wrong-model",
                    "choices": [{"message": {"content": "answer"}}],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 7,
                        "total_tokens": 17,
                    },
                }
            ).encode()

    monkeypatch.setattr(module, "urlopen", lambda *args, **kwargs: Response())
    row = module.request_one(
        endpoint="http://127.0.0.1:1",
        model_id="audit-model",
        expected_model_id="audit-model",
        prompt="public prompt",
        item={"id": "audit-task", "question": "q", "context": "[DOC] evidence"},
        variant="no_skill",
        endpoint_slot=0,
        seed=1,
        max_tokens=8,
        retries=0,
    )
    assert row["ok"] is False
    assert row["usage_status"] == "KNOWN"
    assert row["usage"]["total_tokens"] == 17
