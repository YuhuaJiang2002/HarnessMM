"""Published source manifests use canonical LF bytes on every checkout."""

from hashlib import sha256
from pathlib import Path


def sha256_bytes(payload: bytes) -> str:
    return sha256(payload).hexdigest()


def normalized_text_bytes(payload: bytes) -> bytes:
    return payload.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def published_sha256(path: Path) -> str:
    return sha256_bytes(normalized_text_bytes(path.read_bytes()))
