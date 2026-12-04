"""Frozen source manifests must cover every direct runtime import."""

from __future__ import annotations

import ast
from pathlib import Path

from scripts.run_chisel_four_method_test import source_names

ROOT = Path(__file__).resolve().parents[1]


def test_four_method_source_manifest_is_a_direct_import_closure():
    frozen = set(source_names())
    missing = []
    for name in sorted(frozen):
        if not name.endswith(".py"):
            continue
        tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                modules = [
                    node.module,
                    *(node.module + "." + part.name for part in node.names),
                ]
                for module in modules:
                    path = module.replace(".", "/") + ".py"
                    if (ROOT / path).is_file() and path not in frozen:
                        missing.append((name, path))
    assert not missing
