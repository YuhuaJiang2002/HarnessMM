"""Release manifests use an explicit LF byte policy across platforms."""

import hashlib
from pathlib import Path

from scripts.verify_release import published_sha256


def test_published_hash_normalizes_checkout_crlf_to_lf(tmp_path: Path) -> None:
    path = tmp_path / "source.py"
    path.write_bytes(b"first\r\nsecond\r\n")
    assert published_sha256(path) == hashlib.sha256(b"first\nsecond\n").hexdigest()


def test_binary_bytes_are_not_line_ending_normalized() -> None:
    # The helper is only used for text manifest entries; PNG/GIF/ZIP entries keep
    # their raw bytes in the release verifier.
    from scripts.verify_release import sha256_bytes

    payload = b"\x89PNG\r\n\x1a\n"
    assert sha256_bytes(payload) == hashlib.sha256(payload).hexdigest()
