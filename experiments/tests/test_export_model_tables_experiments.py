"""Experiments-side integration tests for paper/export_model_tables.py (#46)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_exporter():
    script = Path(__file__).resolve().parents[2] / "paper" / "export_model_tables.py"
    spec = importlib.util.spec_from_file_location("export_model_tables_exp", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_cli_introspects_live_experiments_search_and_sampled_spaces(
    tmp_path: Path,
) -> None:
    exporter = _load_exporter()
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    out_dir = tmp_path / "cli_tables"

    written = exporter.main(
        ["--runs-root", str(runs_root), "--output-dir", str(out_dir)]
    )
    assert "search_space.tex" in written
    search_tex = (out_dir / "search_space.tex").read_text(encoding="utf-8")
    assert r"\toprule" in search_tex and r"\bottomrule" in search_tex
    assert r"auto (POD rank at $\tau_{\mathrm{POD}}=99.9\%$)" in search_tex
    assert "cstr\\_non\\_isothermal" in search_tex
    assert "pfr\\_heat" in search_tex
    assert "q2d\\_cmr" in search_tex

    sampled_dir = out_dir / "data_generation" / "sampled"
    sampled_files = sorted(sampled_dir.glob("*.tex"))
    assert len(sampled_files) >= 5
    for tex_file in sampled_files:
        content = tex_file.read_text(encoding="utf-8")
        assert r"\toprule" in content and r"\bottomrule" in content
        assert "|c|" not in content and "|l|" not in content

    defaults = exporter.load_canonical_epoch_defaults()
    assert defaults["pfr_heat"] == (60, 120)
    assert defaults["q2d_cmr"] == (30, 60)
