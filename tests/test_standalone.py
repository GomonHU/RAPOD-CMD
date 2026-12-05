"""Standalone (Cantera) backend: XML reading, reactor models and a complete small reduction
with GRI-Mech 3.0 (shipped with Cantera). Run:  python -m pytest -q tests"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

ct = pytest.importorskip("cantera")
import rapod4  # noqa: E402
import rapod_standalone as rs  # noqa: E402
import standalone_fixtures as fx  # noqa: E402

GRI = str(Path(ct.__file__).parent / "data" / "gri30.yaml")


def test_bundled_xml_conditions():
    kinds = {}
    for f in sorted((ROOT / "xml").glob("*.xml")):
        pts = rs.read_experiment(str(f), rapod4.parse_xml)
        assert len(pts) == rapod4.count_points(str(f)), f.name
        for p in pts:
            assert p.T and p.P and p.X and p.observables, (f.name, p.point)
        kinds[f.name.split("_")[0]] = pts[0].kind
        if pts[0].kind == "idt_rcm":
            assert all(p.vprofile for p in pts), f.name
        if pts[0].kind == "jsr":
            assert pts[0].tres and "IDT" not in pts[0].observables
    assert kinds == {"HPST": "idt_st", "JSR": "jsr", "RCM": "idt_rcm"}


def test_reactor_models(tmp_path):
    fs = fx.write_fixtures(tmp_path / "xml")
    out = {}
    for k in ("ST_CH4", "RCM_CH4", "JSR_CH4"):
        for p in rs.read_experiment(str(fs[k]), rapod4.parse_xml):
            r = rs.simulate(dict(yaml=GRI, point=rs.asdict(p), time_limit=None,
                                 states_csv=str(tmp_path / f"{k}_{p.point}.csv")))
            assert r["error"] is None, r
            out[(k, p.point)] = r["values"]
    # shock tube: IDT falls with temperature, right order of magnitude for methane
    st = [out[("ST_CH4", i)]["IDT"] for i in (1, 2, 3)]
    assert st[0] > st[1] > st[2] > 0 and 1e-4 < st[0] < 2e-3
    # RCM: ignition after the end of compression (not the compression itself)
    assert 1e-4 < out[("RCM_CH4", 1)]["IDT"] < 0.05
    # JSR: more conversion at the higher temperature
    assert out[("JSR_CH4", 2)]["CO"] > out[("JSR_CH4", 1)]["CO"]
    assert (tmp_path / "RCM_CH4_1.csv").exists()


def test_mechanism_builder_removal():
    b = rs.MechanismBuilder(GRI, needs_transport=True)
    g = b.build(["AR", "C2H6"])
    assert g.n_species == b.gas.n_species - 2
    assert "AR" not in g.species_names and g.n_reactions < b.gas.n_reactions
    key = rapod4.reaction_key(b.gas.reaction(37))
    g2 = b.build([], {rapod4.canonical_group(key)}, rapod4.reaction_key, rapod4.canonical_group)
    assert g2.n_reactions < b.gas.n_reactions


def test_reduction_end_to_end(tmp_path):
    fx.write_fixtures(tmp_path / "xml")
    (tmp_path / "mechanisms").mkdir()
    shutil.copy(GRI, tmp_path / "mechanisms" / "gri30.yaml")
    (tmp_path / "job.yaml").write_text("""
name: t
mech_file: mechanisms/gri30.yaml
backend: cantera
threads: 2
method: DRGEP
target_species: [CH4, O2, CO, OH]
keep_species: [N2]
tolerance: 0.1
targets:
  - {xml: xml/ST_CH4, points: "1,3"}
  - {xml: xml/JSR_CH4, points: all, metric: log, tolerance: 0.15}
max_evaluations: 4
reaction_pruning: {enabled: true, max_evaluations: 2}
""")
    other = tmp_path.parent / f"{tmp_path.name}_cwd"
    other.mkdir()
    r = subprocess.run([sys.executable, str(ROOT / "rapod4.py"), "job.yaml", "--root", str(tmp_path)],
                       cwd=other, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "backend cantera" in r.stdout
    final = list((tmp_path / "mechanisms").glob("gri30_DRGEP_*sp_t.inp"))
    assert final, r.stdout[-2000:]
    red = ct.Solution(str(final[0].with_suffix(".yaml")))
    assert red.n_species < 53
