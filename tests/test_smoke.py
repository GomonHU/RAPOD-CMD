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


def test_gui_script_runs_headless(tmp_path, monkeypatch):
    import pytest
    pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("RAPOD_GUI_PREFS", str(tmp_path / "prefs.yaml"))
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "rapod_gui.py"), default_timeout=120)
    at.session_state["root"] = str(ROOT)
    at.run()
    assert not at.exception


def test_gui_folder_and_backend_are_saved(tmp_path, monkeypatch):
    """Loading a job switches to its optima_root; saving writes folder, backend and limits;
    the folder is remembered for the next session."""
    import pytest
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("RAPOD_GUI_PREFS", str(tmp_path / "prefs.yaml"))
    work, start = tmp_path / "work", tmp_path / "start"
    (work / "xml").mkdir(parents=True)
    start.mkdir()
    job = {"name": "j", "mech_file": "mechanisms/m.yaml", "backend": "cantera",
           "optima_root": str(work), "job_time_limit": 30, "target_species": ["CH4"],
           "targets": [{"xml": "xml/x", "points": "all"}]}
    (start / "job.yaml").write_text(yaml.safe_dump(job))
    at = AppTest.from_file(str(ROOT / "rapod_gui.py"), default_timeout=120)
    at.session_state["root"] = str(start)
    at.run()
    next(x for x in at.sidebar.selectbox if x.label == "Load").set_value("job.yaml")
    at.run()
    next(b for b in at.sidebar.button if b.label == "Load selected").click()
    at.run()
    assert not at.exception
    assert Path(at.session_state["root"]).resolve() == work.resolve()
    next(t for t in at.sidebar.text_input if t.label == "Save as").set_value("saved.yaml")
    at.run()
    next(b for b in at.sidebar.button if b.label == "Save configuration").click()
    at.run()
    d = yaml.safe_load((work / "saved.yaml").read_text())
    assert d["backend"] == "cantera" and d["job_time_limit"] == 30
    assert Path(d["optima_root"]).resolve() == work.resolve()
    at2 = AppTest.from_file(str(ROOT / "rapod_gui.py"), default_timeout=120)
    at2.run()
    assert Path(at2.session_state["root"]).resolve() == work.resolve()
