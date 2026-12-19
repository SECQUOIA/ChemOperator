"""chem_operator stands alone: no ``experiments`` imports and no repo-layout assumptions."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import chem_operator

PACKAGE = Path(chem_operator.__file__).resolve().parent
SOURCES = sorted(PACKAGE.rglob("*.py"))


def _label(path: Path) -> str:
    return path.relative_to(PACKAGE.parent).as_posix()


def test_library_never_imports_experiments() -> None:
    found = []
    for path in SOURCES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            found += [f"{_label(path)}:{node.lineno} imports {module}"
                      for module in modules if module.split(".")[0] == "experiments"]
    assert not found, "\n".join(found)


def _is_file_name(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "__file__"


def _callee(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _hops(node: ast.AST) -> int | None:
    """Directories climbed from this module's file, if ``node`` is a path built from ``__file__``."""
    if _is_file_name(node):
        return 0
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        inner = _hops(node.value)
        return None if inner is None else inner + 1
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute)
            and node.value.attr == "parents" and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)):
        inner = _hops(node.value.value)
        return None if inner is None else inner + node.slice.value + 1
    if isinstance(node, ast.Call) and node.args:
        name = _callee(node)
        if name in ("Path", "PurePath", "realpath", "abspath"):
            return _hops(node.args[0])
        if name == "dirname":
            inner = _hops(node.args[0])
            return None if inner is None else inner + 1
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("resolve", "absolute"):
        return _hops(node.func.value)
    return None


def _docstrings(tree: ast.Module) -> set[int]:
    nodes = [tree, *(node for node in ast.walk(tree)
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))]
    return {id(node.body[0].value) for node in nodes
            if node.body and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)}


def test_library_assumes_no_repo_layout() -> None:
    """Paths stay inside the installed package; no project files or PYTHONPATH edits."""
    found = set()
    for path in SOURCES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        docstrings = _docstrings(tree)
        # Directories between this module and the package root's parent: leaving the
        # package means climbing more than this many directories from the file.
        depth = len(path.relative_to(PACKAGE).parts)
        for node in ast.walk(tree):
            where = f"{_label(path)}:{getattr(node, 'lineno', 0)}"
            hops = _hops(node)
            if hops is not None and hops > depth:
                found.add(f"{where} climbs out of the package: {ast.unparse(node)}")
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and id(node) not in docstrings):
                value = node.value.strip()
                if value.split("/")[-1] == "pyproject.toml":
                    found.add(f"{where} looks for pyproject.toml")
                if value == "PYTHONPATH":
                    found.add(f"{where} touches PYTHONPATH")
    assert not found, "\n".join(sorted(found))


def test_library_imports_from_an_unrelated_directory(tmp_path: Path) -> None:
    """Every module imports with only the package on the path, outside the repository."""
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["PYTHONPATH"] = str(PACKAGE.parent)
    script = textwrap.dedent(
        """
        import importlib, pkgutil, sys
        from pathlib import Path

        sys.modules["experiments"] = None
        import chem_operator

        package = Path(chem_operator.__file__).resolve().parent
        for module in pkgutil.walk_packages(chem_operator.__path__, "chem_operator."):
            loaded = importlib.import_module(module.name)
            assert Path(loaded.__file__).resolve().is_relative_to(package), loaded.__file__
        print(package)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == PACKAGE
