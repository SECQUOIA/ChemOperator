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
    assert "physics\\_deeponet\\_physics" in search_tex
    assert "nemo\\_deeponet\\_physics" in search_tex
    assert "pod\\_deeponet\\_fno\\_data" in search_tex
    assert "1e-08" not in search_tex
    assert r"1.00 \times 10^{-8}" in search_tex

    sampled_dir = out_dir / "data_generation" / "sampled"
    sampled_names = {p.stem for p in sampled_dir.glob("*.tex")}
    expected_core = {
        "cstr",
        "pfr",
        "pipe_flow",
        "pipe_flow_transient",
        "pfr_heat",
        "q2d_cmr",
    }
    assert expected_core.issubset(sampled_names)
    for tex_file in sorted(sampled_dir.glob("*.tex")):
        content = tex_file.read_text(encoding="utf-8")
        assert r"\toprule" in content and r"\bottomrule" in content
        assert "|c|" not in content and "|l|" not in content

    defaults = exporter.load_canonical_epoch_defaults()
    assert defaults["pfr_heat"] == (60, 120)
    assert defaults["q2d_cmr"] == (30, 60)
