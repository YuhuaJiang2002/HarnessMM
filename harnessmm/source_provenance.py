"""Repository-local Git receipts for research source freezes.

All Git commands read the supplied checkout. Source-only deployments use an
explicit receipt, validated against the deployment's repository identity.
"""

from __future__ import annotations

from datetime import datetime, timezone
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping
from urllib.parse import urlsplit


DEFAULT_REPOSITORY = "YuhuaJiang2002/HarnessMM"
STATE_FIELDS = {
    "captured_at_utc",
    "repository",
    "head",
    "branch",
    "tracked_status_sha256",
    "tracked_entries",
    "untracked_files",
    "full_diff_sha256",
    "source_tree_sha256",
}
REPOSITORY_PATTERN = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")


class SourceProvenanceError(ValueError):
    """The checkout or source receipt cannot establish its Git identity."""


def git_output(root: Path, *arguments: str) -> str:
    """Read local Git metadata without fetching or consulting another checkout."""
    try:
        result = subprocess.run(
            ["git", *arguments], cwd=root, check=True, capture_output=True,
            text=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise SourceProvenanceError(
            "Cannot read source Git metadata; supply --source-git-state for a source-only deployment"
        ) from error
    return result.stdout


def git_bytes(root: Path, *arguments: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", *arguments], cwd=root, check=True, capture_output=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise SourceProvenanceError(
            "Cannot read source Git metadata; supply --source-git-state "
            "for a source-only deployment"
        ) from error
    return result.stdout


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()


def _require_checkout(root: Path) -> None:
    # Git searches parent directories; never record an enclosing project's HEAD.
    top = Path(git_output(root, "rev-parse", "--show-toplevel").strip()).resolve()
    if top != root.resolve():
        raise SourceProvenanceError("Source directory must be the root of its own Git checkout")


def repository_from_remote(remote: str) -> str:
    """Normalize HTTPS, ssh:// and SCP-style Git remotes to owner/repository."""
    if "://" in remote:
        parsed = urlsplit(remote)
        if parsed.scheme not in {"https", "http", "ssh", "git"} or not parsed.hostname:
            raise SourceProvenanceError("Source remote must identify a hosted Git repository")
        path = parsed.path.lstrip("/")
    else:
        match = re.fullmatch(r"(?:[^/@:\s]+@)?[^/:\s]+:(.+)", remote)
        if match is None:
            raise SourceProvenanceError("Source remote must identify a hosted Git repository")
        path = match.group(1)
    repository = path.rstrip("/").removesuffix(".git")
    if not REPOSITORY_PATTERN.fullmatch(repository):
        raise SourceProvenanceError("Source remote must identify owner/repository")
    return repository


def repository_identity(root: Path) -> str:
    """Use this checkout's origin, or the release identity for a source archive."""
    try:
        _require_checkout(root)
    except SourceProvenanceError:
        return DEFAULT_REPOSITORY
    try:
        remote = git_output(root, "remote", "get-url", "origin").strip()
    except SourceProvenanceError:
        return DEFAULT_REPOSITORY
    return repository_from_remote(remote)


def validate_git_state(
    state: Any, *, expected_repository: str = DEFAULT_REPOSITORY,
) -> dict[str, Any]:
    """Validate the complete receipt before accepting it into a source freeze."""
    if not isinstance(state, Mapping) or set(state) != STATE_FIELDS:
        raise SourceProvenanceError("Source Git state has invalid fields")
    if state["repository"] != expected_repository:
        raise SourceProvenanceError("Source Git state repository differs from the current repository")
    if not isinstance(state["branch"], str) or not state["branch"].strip():
        raise SourceProvenanceError("Source Git state requires a branch (HEAD for a detached checkout)")
    for field, length in (
        ("head", 40),
        ("tracked_status_sha256", 64),
        ("full_diff_sha256", 64),
        ("source_tree_sha256", 64),
    ):
        value = state[field]
        if not isinstance(value, str) or not re.fullmatch(rf"[0-9a-f]{{{length}}}", value):
            raise SourceProvenanceError(f"Source Git state has an invalid {field}")
    tracked = state["tracked_entries"]
    if not isinstance(tracked, list):
        raise SourceProvenanceError("Source Git state has invalid tracked entries")
    for entry in tracked:
        if (
            not isinstance(entry, Mapping)
            or set(entry) not in ({"status", "path"}, {"status", "path", "old_path"})
            or not isinstance(entry["status"], str)
            or not entry["status"]
            or not isinstance(entry["path"], str)
            or not entry["path"]
            or (
                "old_path" in entry
                and (not isinstance(entry["old_path"], str) or not entry["old_path"])
            )
        ):
            raise SourceProvenanceError("Source Git state has invalid tracked entries")
    untracked = state["untracked_files"]
    if not isinstance(untracked, list):
        raise SourceProvenanceError("Source Git state has invalid untracked files")
    for entry in untracked:
        if (
            not isinstance(entry, Mapping)
            or set(entry) != {"path", "sha256", "bytes"}
            or not isinstance(entry["path"], str)
            or not entry["path"]
            or not isinstance(entry["sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
            or type(entry["bytes"]) is not int
            or entry["bytes"] < 0
        ):
            raise SourceProvenanceError("Source Git state has invalid untracked files")
    source_tree = _canonical_sha256({
        "head": state["head"],
        "tracked_status_sha256": state["tracked_status_sha256"],
        "full_diff_sha256": state["full_diff_sha256"],
        "tracked_entries": tracked,
        "untracked_files": untracked,
    })
    if source_tree != state["source_tree_sha256"]:
        raise SourceProvenanceError("Source Git state tree digest is inconsistent")
    try:
        captured = datetime.fromisoformat(state["captured_at_utc"].replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as error:
        raise SourceProvenanceError("Source Git state has an invalid capture time") from error
    if captured.tzinfo is None:
        raise SourceProvenanceError("Source Git state requires an explicit timezone")
    return dict(state)


def _status_entries(root: Path) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    raw = git_bytes(
        root,
        "status",
        "--porcelain=v2",
        "-z",
        "--untracked-files=all",
        "--",
        ".",
    )
    records = [part.decode("utf-8", errors="surrogateescape") for part in raw.split(b"\0") if part]
    tracked: list[dict[str, str]] = []
    untracked: list[dict[str, Any]] = []
    index = 0
    while index < len(records):
        record = records[index]
        index += 1
        if record.startswith("? "):
            relative = record[2:]
            path = root / relative
            if path.is_symlink():
                content = str(path.readlink()).encode("utf-8")
            elif path.is_file():
                content = path.read_bytes()
            else:
                raise SourceProvenanceError(f"Unsupported untracked path: {relative}")
            untracked.append({
                "path": relative.replace("\\", "/"),
                "sha256": hashlib.sha256(content).hexdigest(),
                "bytes": len(content),
            })
            continue
        if record.startswith("! "):
            continue
        if record.startswith("1 "):
            fields = record.split(" ", 8)
            tracked.append({"status": fields[1].replace(".", "") or ".", "path": fields[8]})
            continue
        if record.startswith("2 "):
            fields = record.split(" ", 9)
            old_path = records[index] if index < len(records) else None
            index += 1
            entry = {
                "status": fields[1].replace(".", "") or ".",
                "path": fields[9],
            }
            if old_path is not None:
                entry["old_path"] = old_path
            tracked.append(entry)
            continue
        if record.startswith("u "):
            fields = record.split(" ", 10)
            tracked.append({"status": "U", "path": fields[10]})
            continue
        raise SourceProvenanceError(f"Unsupported Git status record: {record[:80]}")
    tracked.sort(key=lambda entry: entry["path"])
    untracked.sort(key=lambda entry: entry["path"])
    return tracked, untracked


def capture_git_state(root: Path) -> dict[str, Any]:
    """Capture exact tracked, untracked, and full-diff source identity."""
    _require_checkout(root)
    repository = repository_identity(root)
    tracked_entries, untracked_files = _status_entries(root)
    tracked_status = (
        git_output(root, "status", "--porcelain", "--untracked-files=no")
        .strip()
        .encode()
    )
    full_diff_sha256 = hashlib.sha256(
        git_bytes(root, "diff", "--binary", "--no-ext-diff", "HEAD", "--", ".")
    ).hexdigest()
    head = git_output(root, "rev-parse", "HEAD").strip()
    tracked_status_sha256 = hashlib.sha256(tracked_status).hexdigest()
    state = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "repository": repository,
        "head": head,
        "branch": git_output(root, "rev-parse", "--abbrev-ref", "HEAD").strip(),
        "tracked_status_sha256": tracked_status_sha256,
        "tracked_entries": tracked_entries,
        "untracked_files": untracked_files,
        "full_diff_sha256": full_diff_sha256,
        "source_tree_sha256": _canonical_sha256({
            "head": head,
            "tracked_status_sha256": tracked_status_sha256,
            "full_diff_sha256": full_diff_sha256,
            "tracked_entries": tracked_entries,
            "untracked_files": untracked_files,
        }),
    }
    return validate_git_state(state, expected_repository=repository)


def _resolve_python_module(
    root: Path,
    module: str,
    *,
    current: Path,
    level: int = 0,
) -> list[Path]:
    if level:
        package_parts = list(current.relative_to(root).with_suffix("").parts[:-1])
        trim = max(0, level - 1)
        base_parts = package_parts[: len(package_parts) - trim] if trim else package_parts
        module_parts = base_parts + ([part for part in module.split(".") if part] if module else [])
    else:
        module_parts = [part for part in module.split(".") if part]
    if not module_parts or module_parts[0] not in {"harnessmm", "scripts", "integrations", "phiagent"}:
        return []
    relative = Path(*module_parts)
    candidates = [
        root / relative.with_suffix(".py"),
        root / relative / "__init__.py",
    ]
    return [path.resolve() for path in candidates if path.is_file()]


def python_dependency_closure(
    root: Path,
    entrypoints: list[str] | tuple[str, ...],
) -> tuple[str, ...]:
    """Resolve local Python imports transitively and include package initializers."""

    root = root.resolve()
    pending = [root / relative for relative in entrypoints]
    discovered: set[Path] = set()
    while pending:
        path = pending.pop().resolve()
        if path in discovered:
            continue
        if not path.is_file() or path.suffix != ".py":
            raise SourceProvenanceError(f"Runtime dependency is absent: {path}")
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, SyntaxError) as error:
            raise SourceProvenanceError(f"Cannot parse runtime dependency: {path}") from error
        discovered.add(path)
        for parent in path.parents:
            if parent == root:
                break
            initializer = parent / "__init__.py"
            if initializer.is_file():
                pending.append(initializer)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    pending.extend(
                        _resolve_python_module(
                            root,
                            alias.name,
                            current=path,
                        )
                    )
            elif isinstance(node, ast.ImportFrom):
                pending.extend(
                    _resolve_python_module(
                        root,
                        node.module or "",
                        current=path,
                        level=node.level,
                    )
                )
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    module_name = (
                        f"{node.module}.{alias.name}"
                        if node.module
                        else alias.name
                    )
                    pending.extend(
                        _resolve_python_module(
                            root,
                            module_name,
                            current=path,
                            level=node.level,
                        )
                    )
    return tuple(
        sorted(path.relative_to(root).as_posix() for path in discovered)
    )


def main() -> None:
    """Print a source receipt for deployment without Git metadata."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="source checkout root")
    args = parser.parse_args()
    print(json.dumps(capture_git_state(args.root), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
