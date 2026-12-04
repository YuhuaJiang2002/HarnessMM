"""SearchQA campaign integrity: freeze binding, artifact digests, usage accounting."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from harnessmm import source_provenance as provenance
from scripts import run_searchqa_residual_meta_campaign as campaign


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def frozen_protocol(root: Path, split_ids: dict[str, list[str]]) -> dict:
    snapshot = root / "source_snapshot" / "harnessmm" / "source_provenance.py"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(provenance.__file__), snapshot)
    prompts = {}
    for variant in campaign.VARIANTS:
        path = root / "prompts" / f"{variant}.system.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("public system prompt\n", encoding="utf-8")
        prompts[variant] = {"sha256": campaign.file_sha256(path)}
    splits = {}
    for split, ids in split_ids.items():
        path = root / "partitions" / f"{split}-ids.json"
        write_json(path, ids)
        splits[split] = {
            "count": len(ids),
            "ids_sha256": campaign.file_sha256(path),
            "canonical_id_sha256": campaign.canonical_hash(ids),
        }
    protocol = {
        "schema_version": campaign.PROTOCOL_SCHEMA,
        "execution": {
            "runner_sha256": campaign.file_sha256(Path(campaign.__file__)),
            "provenance_source_sha256": campaign.file_sha256(snapshot),
        },
        "response_matrix": {"prompts": prompts},
        "partition": {"splits": splits},
    }
    protocol["canonical_sha256"] = campaign.canonical_hash(protocol)
    write_json(root / "protocol.json", protocol)
    return protocol


def test_a_valid_frozen_partition_loads(tmp_path):
    frozen_protocol(tmp_path, {"discovery": ["a", "b"], "calibration": ["c"]})
    loaded = campaign.load_protocol(tmp_path)
    assert loaded["partition"]["splits"]["discovery"]["count"] == 2


def test_partition_members_are_bound_by_the_frozen_protocol(tmp_path):
    frozen_protocol(tmp_path, {"discovery": ["a", "b"], "calibration": ["c"]})
    write_json(
        tmp_path / "partitions" / "discovery-ids.json", ["tampered-after-freeze"]
    )
    with pytest.raises(RuntimeError):
        campaign.load_protocol(tmp_path)


def test_partition_count_and_overlap_are_rejected(tmp_path):
    frozen_protocol(tmp_path, {"discovery": ["a", "b"], "calibration": ["b"]})
    with pytest.raises(RuntimeError):
        campaign.load_protocol(tmp_path)


def test_frozen_member_hash_must_match_even_with_a_fresh_file_digest(tmp_path):
    frozen_protocol(tmp_path, {"discovery": ["a", "b"], "calibration": ["c"]})
    protocol = json.loads((tmp_path / "protocol.json").read_text(encoding="utf-8"))
    path = tmp_path / "partitions" / "discovery-ids.json"
    write_json(path, ["x", "y"])
    protocol["partition"]["splits"]["discovery"]["ids_sha256"] = campaign.file_sha256(
        path
    )
    protocol["canonical_sha256"] = campaign.canonical_hash(
        {key: value for key, value in protocol.items() if key != "canonical_sha256"}
    )
    write_json(tmp_path / "protocol.json", protocol)
    with pytest.raises(RuntimeError):
        campaign.load_protocol(tmp_path)


def test_response_log_must_match_its_frozen_summary_digest(tmp_path):
    split, variant = "discovery", "no_skill"
    log = tmp_path / "responses" / split / f"{variant}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps({"id": "t1", "ok": True}) + "\n", encoding="utf-8")
    summary = {
        "status": "COMPLETE",
        "expected_rows": 1,
        "valid_rows": 1,
        "failed_rows": 0,
        "response_log_sha256": "0" * 64,
    }
    summary["canonical_sha256"] = campaign.canonical_hash(summary)
    write_json(tmp_path / "responses" / split / f"{variant}.summary.json", summary)
    with pytest.raises(RuntimeError):
        campaign._response_map(tmp_path, split, variant)


def test_failed_request_does_not_report_zero_known_usage(monkeypatch):
    def offline(*args, **kwargs):
        raise campaign.URLError("offline")

    monkeypatch.setattr(campaign, "urlopen", offline)
    row = campaign.request_one(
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
    assert row["usage"] == {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
    }
    assert row["usage_status"] == "unknown"
    assert row["attempts"][0]["usage_status"] == "unknown"


def test_missing_success_usage_is_not_promoted_to_zero(monkeypatch):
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
                        {"message": {"content": "answer"}, "finish_reason": "stop"}
                    ],
                }
            ).encode()

    monkeypatch.setattr(campaign, "urlopen", lambda *args, **kwargs: Response())
    row = campaign.request_one(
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
    assert row["usage"]["total_tokens"] is None
    assert row["usage_status"] == "unknown"


def test_usage_status_distinguishes_partial_and_inconsistent_counters():
    assert campaign.parse_usage({"usage": {}})["usage_status"] == "unknown"
    partial = campaign.parse_usage({"usage": {"total_tokens": 9}})
    assert partial["usage_status"] == "partial"
    assert partial["prompt_tokens"] is None
    inconsistent = campaign.parse_usage(
        {"usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 99}}
    )
    assert inconsistent["usage_status"] == "inconsistent"
    known = campaign.parse_usage(
        {"usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}}
    )
    assert known["usage_status"] == "known"
    assert campaign.exact_usage({"usage": known, "usage_status": "known"}) is not None
    assert campaign.exact_usage({"usage": partial, "usage_status": "partial"}) is None


def test_a_truncated_context_always_carries_the_marker():
    context = "first document[DOC]" + "x" * 200
    text = campaign.truncate_context(context, 30)
    assert text.startswith("first document")
    assert text.endswith("...[truncated]")
    short = campaign.truncate_context("short", 30)
    assert short == "short"
