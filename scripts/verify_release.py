"""Verify the published bytes of extracted source files without importing them."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harnessmm.release_integrity import published_sha256, sha256_bytes


def main():
    root = ROOT
    manifest = json.loads((root / 'SOURCE_MANIFEST.json').read_text())
    failures = []
    for item in manifest['files']:
        path = root / item['path']
        if not path.is_file():
            failures.append(f"Missing: {item['path']}")
        elif published_sha256(path) != item['published_sha256']:
            failures.append(f"Changed: {item['path']}")
    reference = root / 'reproduction' / 'humaneval_v23'
    reference_manifest = json.loads((reference / 'SOURCE_MANIFEST.json').read_text())
    for item in reference_manifest['files']:
        path = reference / item['path']
        if not path.is_file() or published_sha256(path) != item['sha256']:
            failures.append(f"Changed archived reference: {item['path']}")
    if failures:
        raise SystemExit('\n'.join(failures))
    print(f"Verified {len(manifest['files'])} extracted source files.")
    print(f"Verified {len(reference_manifest['files'])} archived HumanEval modules.")


if __name__ == '__main__':
    main()
