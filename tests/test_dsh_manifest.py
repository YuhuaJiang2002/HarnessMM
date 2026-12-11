"""Check the desktop bundle metadata before attempting a DSH installation."""

import json
from pathlib import Path


BUNDLE = Path(__file__).resolve().parents[1] / "dsh-plugin" / "harnessmm-desktop"


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate manifest key: {key}")
        result[key] = value
    return result


def test_desktop_manifest_is_valid_json_without_duplicate_keys():
    manifest = json.loads(
        (BUNDLE / "package.json").read_text(encoding="utf-8"),
        object_pairs_hook=unique_keys,
    )
    assert manifest["name"] == "dsh-harnessmm"
    assert manifest["dsh"]["compatibility"]["dsh"] == manifest["engines"]["dsh"]
    assert set(manifest["dsh"]["compatibility"]["profiles"]) == {
        "headless", "web", "desktop",
    }
    for path in (manifest["main"], manifest["dsh"]["bundle"]["patch"]):
        assert (BUNDLE / path).is_file(), f"Missing bundle file: {path}"
