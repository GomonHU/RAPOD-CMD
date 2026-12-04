"""Smoke tests. Run from the repository (= Optima++ root) folder:  python -m pytest -q tests"""
import glob
import py_compile
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_everything_compiles():
    for f in ROOT.glob("*.py"):
        py_compile.compile(str(f), doraise=True)


def test_example_jobs_parse():
    for f in ROOT.glob("*.yaml"):
        cfg = yaml.safe_load(f.read_text())
        assert isinstance(cfg, dict) and cfg.get("targets"), f.name


def test_datared_selection_on_bundled_xml():
    import datared_core as dc
    import datared_xml as dxm
    files = [f for f in sorted(glob.glob(str(ROOT / "xml" / "*.xml"))) if "_mod" not in f]
    assert files
    df = dxm.build_table(files, None, [], [], ROOT)
    assert len(df) > 100 and {"T", "p", "phi", "Kind"} <= set(df.columns)
    mapped, ptypes = dxm.parse_features(dxm.DEFAULT_FEATURES, df)
    work = dxm.prepare(df, mapped)
    r = dxm.select(work, mapped, ptypes, ["Kind"], 20, "medoids", dc.ENGINE_PAM, 0.7, False, "ErrF", "median")
    assert 1 <= len(r["sel"]) <= 20
    assert r["energy"] > 0.9
    block = dxm.rapod_block(r["sel"], dict(zip(df["Xmlid"], df["Kind"])))
    assert block.startswith("# generated") and "targets:" in block


def test_gui_script_runs_headless():
    import pytest
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "rapod_gui.py"), default_timeout=120)
    at.session_state["root"] = str(ROOT)
    at.run()
    assert not at.exception
