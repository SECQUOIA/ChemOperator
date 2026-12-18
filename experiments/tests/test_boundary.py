"""The experiments package and its tests use only chem_operator's public modules."""

from __future__ import annotations

import ast
from pathlib import Path

import experiments

PACKAGE = Path(experiments.__file__).resolve().parent
TESTS = Path(__file__).resolve().parent


def _is_private(dotted: str) -> bool:
    parts = dotted.split(".")
    return parts[0] == "chem_operator" and any(part.startswith("_") for part in parts[1:])


def _private_imports() -> set[tuple[str, str]]:
    files = [(path, path.relative_to(PACKAGE).as_posix()) for path in PACKAGE.rglob("*.py")]
    files += [(path, f"tests/{path.relative_to(TESTS).as_posix()}") for path in TESTS.rglob("*.py")]
    found = set()
    for path, label in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [f"{node.module}.{alias.name}" for alias in node.names]
            else:
                continue
            found |= {(label, name) for name in names if _is_private(name)}
    return found


def test_experiments_import_only_public_chem_operator_modules() -> None:
    found = sorted(_private_imports())
    assert not found, "\n".join(f"{label} imports {name}" for label, name in found)
