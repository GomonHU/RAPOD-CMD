#!/usr/bin/env python3
"""
RAPOD4 GUI - Streamlit front end for rapod4.py

Start it from the Optima++ root folder (where bin/Release/OptimaPP is), or from any
folder with mechanisms/ and xml/ for the standalone (Cantera) backend:
    streamlit run rapod_gui.py
"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

_T0 = time.time()      # start-up timing: the [rapod_gui] lines in the terminal show where the time goes

print(f"[rapod_gui] stage 1 reached after {time.time() - _T0:.1f} s", flush=True)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rapod4  # noqa: E402

st.set_page_config(page_title="RAPOD4 - mechanism reduction", layout="wide")

METHOD_INFO = {
    "DRGEP": "DRG with Error Propagation (Pepiot-Desjardins & Pitsch 2008) - recommended",
    "DRG": "Directed Relation Graph (Lu & Law 2005)",
    "PFA": "Path Flux Analysis, 2 generations (Sun et al. 2010)",
}
METRIC_INFO = {
    "relative": "|y_red - y_det| / |y_det|  (max over the points of a dataset)",
    "log": "|ln(y_red / y_det)|",
    "errf": "Optima++ E value against the detailed results (outputs/<ref>/xmls)",
}
SOLVERS = ["OS", "cantera", "ZRK", "FM"]

print(f"[rapod_gui] stage 2 reached after {time.time() - _T0:.1f} s", flush=True)
# =============================================================================
# helpers
# =============================================================================
PREFS = Path(os.environ.get("RAPOD_GUI_PREFS", Path.home() / ".rapod_gui.yaml"))


def load_prefs() -> dict:
    """GUI settings kept between sessions (last working folder)."""
    try:
        return yaml.safe_load(PREFS.read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}


def save_prefs(**kw):
    d = load_prefs()
    if all(d.get(k) == v for k, v in kw.items()):
        return
    d.update(kw)
    try:
        PREFS.write_text(yaml.safe_dump(d, sort_keys=False))
    except OSError:
        pass


def root() -> Path:
    return Path(st.session_state.get("root", os.getcwd())).expanduser()


@st.cache_data(show_spinner=False)
def mech_species(path: str, mtime: float) -> list[str]:
    """Species names from the SPECIES block of a Chemkin file (or a Cantera YAML file)."""
    if path.lower().endswith((".yaml", ".yml")):
        d = yaml.safe_load(Path(path).read_text(errors="replace")) or {}
        return [str(sp_["name"]) for sp_ in d.get("species", [])]
    txt = Path(path).read_text(errors="replace")
    out, inside = [], False
    for line in txt.splitlines():
        s = line.split("!")[0].strip()
        if not s:
            continue
        u = s.upper()
        if not inside and re.match(r"^SPEC(IES)?\b", u):
            inside = True
            s = re.sub(r"^\S+", "", s).strip()
            u = s.upper()
        if inside:
            if u.startswith("END"):
                break
            if re.match(r"^(THERMO|REAC)", u):
                break
            toks = s.split()
            if toks and toks[-1].upper() == "END":
                out += toks[:-1]
                break
            out += toks
    return out

print(f"[rapod_gui] stage 3 reached after {time.time() - _T0:.1f} s", flush=True)
@st.cache_data(show_spinner=False)
def mech_composition(path: str, mtime: float) -> dict:
    """{species: {element: count}} from the THERMO block (NASA 7 format, line 1)."""
    if path.lower().endswith((".yaml", ".yml")):
        d = yaml.safe_load(Path(path).read_text(errors="replace")) or {}
        return {str(sp_["name"]).upper(): {str(e).upper(): int(round(float(n)))
                                           for e, n in (sp_.get("composition") or {}).items()}
                for sp_ in d.get("species", [])}
    comp, inside = {}, False
    for line in Path(path).read_text(errors="replace").splitlines():
        u = line[:6].upper()
        if u.startswith("THER"):
            inside = True
            continue
        if not inside:
            continue
        if u.startswith("END") or u.startswith("REAC"):
            break
        if len(line) >= 80 and line[79] == "1" and line.strip():
            name = line[:18].split()[0] if line[:18].split() else None
            if not name:
                continue
            el = {}
            fields = [line[24 + 5 * k: 29 + 5 * k] for k in range(4)]
            if len(line) > 78:
                fields.append(line[73:78])
            for f in fields:
                e, n = f[:2].strip().upper(), f[2:].strip()
                if e and e != "0":
                    try:
                        if float(n) > 0:
                            el[e] = el.get(e, 0) + int(round(float(n)))
                    except ValueError:
                        pass
            comp[name.upper()] = el
    return comp

print(f"[rapod_gui] stage 4 reached after {time.time() - _T0:.1f} s", flush=True)
def keep_rule_species(c: dict, species: list[str], comp: dict) -> list[str]:
    out = []
    rx = None
    if c["keep_regex"]:
        try:
            rx = re.compile(c["keep_regex"])
        except re.error:
            rx = None
    for sname in species:
        e = comp.get(sname.upper(), {})
        nC, nO = e.get("C", 0), e.get("O", 0)
        hit = c["keep_min_C"] > 0 and nC >= c["keep_min_C"] and \
            (c["keep_max_C"] <= 0 or nC <= c["keep_max_C"]) and nO >= c["keep_min_O"]
        if hit or (rx is not None and rx.search(sname)):
            out.append(sname)
    return out

print(f"[rapod_gui] stage 5 reached after {time.time() - _T0:.1f} s", flush=True)
@st.cache_data(show_spinner=False)
def xml_info(path: str, mtime: float) -> dict:
    import xml.etree.ElementTree as ET
    info = {"type": "?", "points": rapod4.count_points(path), "T": "", "p": "", "phi": ""}
    try:
        r = rapod4.parse_xml(path)
        info["type"] = (r.findtext("experimentType") or "?").strip()
        app = r.find("apparatus")
        if app is not None:
            info["type"] += f" / {(app.findtext('kind') or '').strip()}"
        g = r.find("dataGroup")
        if g is not None:
            ids = {p.get("id"): (p.get("name"), p.get("units")) for p in g.findall("property")}
            cols = {}
            for dp in g.findall("dataPoint"):
                for c in dp:
                    try:
                        cols.setdefault(c.tag, []).append(float(c.text))
                    except (TypeError, ValueError):
                        pass
            for pid, (name, unit) in ids.items():
                if name in ("temperature", "pressure") and pid in cols:
                    v = cols[pid]
                    info["T" if name == "temperature" else "p"] = \
                        f"{min(v):.4g}-{max(v):.4g} {unit or ''}"
    except Exception:
        pass
    return info

print(f"[rapod_gui] stage 6 reached after {time.time() - _T0:.1f} s", flush=True)
def list_files(folder: str, pattern: str) -> list[str]:
    d = root() / folder
    if not d.is_dir():
        return []
    return sorted(str(p.relative_to(root())) for p in d.glob(pattern))


def job_dir(name: str) -> Path:
    return root() / "rapod" / name


WINDOWS = os.name == "nt"


def pid_alive(pid: int) -> bool:
    if WINDOWS:
        # os.kill(pid, 0) would send CTRL_C_EVENT on Windows - query the process instead
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)      # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        k32.CloseHandle(h)
        return bool(ok) and code.value == 259        # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def stop_pid(pid: int):
    """Stop rapod4 together with Optima++ and its solvers."""
    if WINDOWS:
        subprocess.call(["taskkill", "/F", "/T", "/PID", str(pid)],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        os.kill(pid, signal.SIGTERM)


def optima_path(c: dict) -> Path:
    """Optima++ executable relative to the root folder (finds OptimaPP.exe on Windows)."""
    cwd = os.getcwd()
    try:
        os.chdir(root())
        return root() / rapod4.resolve_optima(c["optima"])
    except OSError:
        return root() / c["optima"]
    finally:
        os.chdir(cwd)


def backend_of(c: dict) -> str:
    """Simulation backend the job will use: 'optima' or 'cantera' (standalone)."""
    b = c.get("backend", "auto")
    if b == "auto":
        return "optima" if optima_path(c).exists() else "cantera"
    return b


def running_pid(name: str) -> int | None:
    f = job_dir(name) / "gui_run.pid"
    if f.exists():
        try:
            pid = int(f.read_text().strip())
            if pid_alive(pid):
                # reap zombies of processes we started (POSIX only)
                if not WINDOWS:
                    try:
                        if os.waitpid(pid, os.WNOHANG)[0] == pid:
                            return None
                    except ChildProcessError:
                        pass
                return pid
        except ValueError:
            pass
    return None


def defaults() -> dict:
    return dict(
        name="job1", mech="", tran="", solver="OS", threads=8, backend="auto", optima_root="",
        job_time_limit=0,
        optima="./bin/Release/OptimaPP", settings_tag="", timeout=0, timeout_factor=5.0,
        method="DRGEP", target_species=[], keep_species=["N2", "AR", "HE"],
        keep_min_C=0, keep_max_C=0, keep_min_O=0, keep_regex="", keep_follow=False,
        sel=False, sel_sources=[], sel_eps="auto", sel_max=8, sel_share=0.5, sel_protect_rx=True, sel_core_src=False,
        metric="relative", tolerance=0.05, eps_start=0.01, max_eval=12,
        dT=15.0, log_t=25, max_pts=80,
        sa=False, sa_factor=10.0, sa_max=30, rxn=False, rxn_max=10,
        lump=False, lump_max=8, lump_thermo=3.0, lump_share=0.7, lump_minC=2, ckpt=True,
        keep_outputs=True, fdb="",
        targets=pd.DataFrame(columns=["use", "xml", "points", "tolerance", "metric", "solver", "species"]),
    )


def to_yaml_dict(c: dict) -> dict:
    d = {
        "name": c["name"], "mech_file": c["mech"], "solver": c["solver"],
        "threads": int(c["threads"]), "optima": c["optima"], "method": c["method"],
        "backend": c.get("backend", "auto"), "optima_root": str(root().resolve()),
        "target_species": list(c["target_species"]), "keep_species": list(c["keep_species"]),
        "keep_rule": {"min_carbon": int(c["keep_min_C"]), "max_carbon": int(c["keep_max_C"]),
                      "min_oxygen": int(c["keep_min_O"]), "regex": c["keep_regex"],
                      "follow_dependencies": bool(c["keep_follow"])},
        "selective": {"enabled": bool(c["sel"]), "core_sources": list(c["sel_sources"]),
                      "core_eps": (str(c["sel_eps"]).strip() or "auto"),
                      "max_evaluations": int(c["sel_max"]), "error_share": float(c["sel_share"]),
                      "protect_core_reactions": bool(c["sel_protect_rx"]),
                      "core_as_sources": bool(c["sel_core_src"])},
        "error": {"metric": c["metric"], "floor": float(c.get("floor", 0.0))}, "tolerance": float(c["tolerance"]),
        "eps_start": float(c["eps_start"]) if c["eps_start"] else None,
        "max_evaluations": int(c["max_eval"]),
        "sampling": {"dT": float(c["dT"]), "log_time_points": int(c["log_t"]),
                     "max_points": int(c["max_pts"])},
        "sensitivity_stage": {"enabled": bool(c["sa"]), "score_factor": float(c["sa_factor"]),
                              "max_candidates": int(c["sa_max"]),
                              "scope": c.get("sa_scope", "borderline"),
                              "batch": bool(c.get("sa_batch", True)),
                              "max_evaluations": int(c.get("sa_max_eval", 200))},
        "reaction_pruning": {"enabled": bool(c["rxn"]), "max_evaluations": int(c["rxn_max"])},
        "lumping": {"enabled": bool(c.get("lump", False)), "max_evaluations": int(c.get("lump_max", 8)),
                    "thermo_tolerance": float(c.get("lump_thermo", 3.0)),
                    "share_tolerance": float(c.get("lump_share", 0.7)),
                    "min_carbon": int(c.get("lump_minC", 2))},
        "checkpoints": bool(c.get("ckpt", True)),
        "workdir": "rapod", "keep_optima_outputs": bool(c["keep_outputs"]),
        "targets": [],
    }
    if c["tran"]:
        d["tran_file"] = c["tran"]
    if c["settings_tag"]:
        d["settings_tag"] = c["settings_tag"]
    if c["timeout"]:
        d["timeout"] = float(c["timeout"])
    if c.get("job_time_limit"):
        d["job_time_limit"] = float(c["job_time_limit"])
    d["timeout_factor"] = float(c["timeout_factor"])
    if c.get("fdb"):
        d["flame_database"] = {"name": c["fdb"]}
    for _, r in c["targets"].iterrows():
        if not r.get("use", True) or not str(r.get("xml", "")).strip():
            continue
        t = {"xml": r["xml"], "points": str(r["points"] or "all"),
             "tolerance": float(r["tolerance"]) if pd.notna(r["tolerance"]) else float(c["tolerance"])}
        m = r.get("metric", "")
        if isinstance(m, str) and m.strip() and m.strip() != "default":
            t["metric"] = m.strip()
        sv = r.get("solver", "")
        if isinstance(sv, str) and sv.strip() and sv.strip() != "default":
            t["solver"] = sv.strip()
        spc = rapod4._species_list(r.get("species", ""))
        if spc:
            t["species"] = spc
        d["targets"].append(t)
    return d


def from_yaml_dict(d: dict) -> dict:
    c = defaults()
    c["name"] = d.get("name", c["name"])
    c["mech"] = d.get("mech_file") or (f"mechanisms/{d['mechanism']}.inp" if d.get("mechanism") else "")
    for k_cfg, k in [("tran_file", "tran"), ("solver", "solver"), ("threads", "threads"),
                     ("optima", "optima"), ("settings_tag", "settings_tag"), ("timeout", "timeout"),
                     ("backend", "backend"), ("optima_root", "optima_root"),
                     ("job_time_limit", "job_time_limit"),
                     ("method", "method"), ("tolerance", "tolerance"), ("timeout_factor", "timeout_factor"), ("eps_start", "eps_start"),
                     ("max_evaluations", "max_eval"), ("keep_optima_outputs", "keep_outputs")]:
        if d.get(k_cfg) is not None:
            c[k] = d[k_cfg]
    c["target_species"] = rapod4._species_list(d.get("target_species"))
    c["keep_species"] = rapod4._species_list(d.get("keep_species"))
    kr = d.get("keep_rule") or {}
    c["keep_min_C"] = int(kr.get("min_carbon", 0) or 0)
    c["keep_max_C"] = int(kr.get("max_carbon", 0) or 0)
    c["keep_min_O"] = int(kr.get("min_oxygen", 0) or 0)
    c["keep_regex"] = str(kr.get("regex", "") or "")
    c["keep_follow"] = bool(kr.get("follow_dependencies", False))
    fd = d.get("flame_database") or {}
    c["fdb"] = (fd if isinstance(fd, str) else fd.get("name", "")) or ""
    se = d.get("selective") or {}
    c["sel"] = bool(se.get("enabled", False))
    c["sel_sources"] = rapod4._species_list(se.get("core_sources"))
    c["sel_eps"] = str(se.get("core_eps", "auto") if se.get("core_eps") is not None else "auto")
    c["sel_max"] = int(se.get("max_evaluations", 8))
    c["sel_share"] = float(se.get("error_share", 0.5))
    c["sel_protect_rx"] = bool(se.get("protect_core_reactions", True))
    c["sel_core_src"] = bool(se.get("core_as_sources", False))
    c["metric"] = (d.get("error") or {}).get("metric", c["metric"])
    c["floor"] = float((d.get("error") or {}).get("floor", 0.0))
    s = d.get("sampling") or {}
    c["dT"], c["log_t"], c["max_pts"] = s.get("dT", c["dT"]), s.get("log_time_points", c["log_t"]), \
        s.get("max_points", c["max_pts"])
    s = d.get("sensitivity_stage") or {}
    c["sa"], c["sa_factor"], c["sa_max"] = s.get("enabled", False), s.get("score_factor", 10.0), \
        s.get("max_candidates", 30)
    c["sa_scope"] = s.get("scope", "borderline")
    c["sa_batch"] = s.get("batch", True)
    c["sa_max_eval"] = s.get("max_evaluations", 200)
    s = d.get("reaction_pruning") or {}
    c["rxn"], c["rxn_max"] = s.get("enabled", False), s.get("max_evaluations", 10)
    s = d.get("lumping") or {}
    c["lump"], c["lump_max"] = s.get("enabled", False), s.get("max_evaluations", 8)
    c["lump_thermo"] = s.get("thermo_tolerance", 3.0)
    c["lump_share"] = s.get("share_tolerance", 0.7)
    c["lump_minC"] = s.get("min_carbon", 2)
    c["ckpt"] = d.get("checkpoints", True)
    rows = []
    for t in d.get("targets", []):
        rows.append({"use": True, "xml": rapod4._xml_path(t["xml"]),
                     "points": str(t.get("points", "all")),
                     "tolerance": float(str(t.get("tolerance", c["tolerance"])).replace(",", ".")),
                     "metric": t.get("metric", "default"),
                     "solver": t.get("solver", "default"),
                     "species": ", ".join(rapod4._species_list(t.get("species")))})
    c["targets"] = pd.DataFrame(rows, columns=["use", "xml", "points", "tolerance", "metric", "solver", "species"])
    return c


def flame_dbs() -> list[str]:
    """Zero-RK flame databases (job copies made by RAPOD4 are hidden)."""
    d = root() / "ZRKFlameDatabases"
    if not d.is_dir():
        return []
    return sorted(p.name for p in d.iterdir()
                  if p.is_dir() and "__rapod_" not in p.name and (p / "solutions").exists())


def zrk_flame_targets(c: dict) -> list[str]:
    out = []
    for _, r in c["targets"].iterrows() if len(c["targets"]) else []:
        if not r.get("use", True):
            continue
        sv = r.get("solver", "default")
        sv = c["solver"] if (not isinstance(sv, str) or sv in ("", "default")) else sv
        x = root() / str(r["xml"])
        if sv == "ZRK" and x.exists() and rapod4.is_flame(str(x)):
            out.append(str(r["xml"]))
    return out


def suggest_metric(exp_type: str) -> str:
    t = str(exp_type).lower()
    if "concentration" in t or "outlet" in t or "species" in t:
        return "log"
    if "ignition" in t or "burning velocity" in t or "flame speed" in t:
        return "relative"
    return "default"


def solver_warnings(c: dict) -> list[str]:
    """Non-blocking hints, e.g. Zero-RK executables missing from executables/zero-rk/."""
    out = []
    if not len(c["targets"]):
        return out
    d = root() / "executables" / "zero-rk"
    seen = set()
    if zrk_flame_targets(c) and not c.get("fdb"):
        out.append("Zero-RK flame targets without a flame database: cold starts of the Zero-RK "
                   "flame solver often fail or hang. Build/select one on the Advanced tab.")
    for _, r in c["targets"].iterrows():
        if not r.get("use", True):
            continue
        sv = r.get("solver", "default")
        sv = c["solver"] if (not isinstance(sv, str) or sv in ("", "default")) else sv
        if sv != "ZRK" or not (root() / str(r["xml"])).exists():
            continue
        need = rapod4.ZRK_EXECUTABLES[rapod4.experiment_kind(str(root() / str(r["xml"])))]
        if not any((d / n).exists() for n in need):
            m = " or ".join(need)
            if m not in seen:
                seen.add(m)
                out.append(f"Zero-RK selected for {Path(str(r['xml'])).name}, but {m} is not in "
                           "executables/zero-rk/ (see the README there). The run will fail unless "
                           "Optima++ finds it elsewhere.")
    return out


def check(c: dict, species: list[str]) -> list[str]:
    """Problems that would stop rapod4.py."""
    errs = []
    if not c["mech"] or not (root() / c["mech"]).exists():
        errs.append("Select a mechanism file.")
    standalone = backend_of(c) == "cantera"
    if not standalone and not optima_path(c).exists():
        errs.append(f"Optima++ executable not found: {c['optima']} (is the root folder right? "
                    "Or choose the standalone Cantera backend.)")
    if not c["target_species"]:
        errs.append("Choose at least one target species.")
    if species:
        bad = [s for s in list(c["target_species"]) + list(c["keep_species"]) if s not in species]
        if bad:
            errs.append(f"Not in the mechanism: {', '.join(bad)}")
    used = c["targets"][c["targets"]["use"] == True] if len(c["targets"]) else c["targets"]  # noqa: E712
    if len(used) == 0:
        errs.append("Add at least one XML target.")
    for _, r in used.iterrows():
        x = root() / str(r["xml"])
        if not x.exists():
            errs.append(f"XML not found: {r['xml']}")
            continue
        n = rapod4.count_points(str(x))
        try:
            pts = rapod4._parse_points(r["points"], n)
        except ValueError:
            errs.append(f"{r['xml']}: cannot read points '{r['points']}'")
            continue
        bad = [p for p in pts if p < 1 or p > n]
        if bad:
            errs.append(f"{Path(str(r['xml'])).name}: only {n} datapoints, invalid {bad}")
        if species:
            bad = [s for s in rapod4._species_list(r.get("species", "")) if s not in species]
            if bad:
                errs.append(f"{Path(str(r['xml'])).name}: unknown species {bad}")
    flames = [str(r["xml"]) for _, r in used.iterrows()
              if (root() / str(r["xml"])).exists() and rapod4.is_flame(str(root() / str(r["xml"])))]
    yaml_mech = str(c["mech"]).lower().endswith((".yaml", ".yml"))
    if standalone:
        if yaml_mech:
            flames = []                          # transport data is in the YAML file
        if c["metric"] == "errf" or any(str(r.get("metric", "")) == "errf"
                                        for _, r in used.iterrows()):
            errs.append("The errf metric needs Optima++; use relative or log with the "
                        "standalone backend.")
    elif yaml_mech:
        errs.append("Optima++ needs a Chemkin mechanism (.inp); YAML files work only with the "
                    "standalone backend.")
    if flames and not c["tran"]:
        errs.append(f"{Path(flames[0]).name} is a flame: select a transport file.")
    elif flames and c["mech"] and (root() / c["mech"]).exists():
        have = rapod4.transport_species(str(root() / c["tran"]))
        miss = [s_ for s_ in species if s_.upper() not in have]
        if miss:
            errs.append(f"{len(miss)} species have no transport data in {c['tran']} "
                        f"(the flame solver would stop): {' '.join(miss[:30])}"
                        + (" …" if len(miss) > 30 else ""))
    if c.get("fdb") and not (root() / "ZRKFlameDatabases" / c["fdb"] / "solutions").exists():
        errs.append(f"Flame database not found: ZRKFlameDatabases/{c['fdb']}")
    if c["keep_regex"]:
        try:
            re.compile(c["keep_regex"])
        except re.error as e:
            errs.append(f"Keep rule regex is invalid: {e}")
    if not re.match(r"^[A-Za-z0-9_\-]+$", c["name"] or ""):
        errs.append("Job name: letters, digits, '_' and '-' only.")
    return errs


# =============================================================================
# state
# =============================================================================
if "_pending_root" in st.session_state:          # set by "Load": switch to the job's folder
    st.session_state["root"] = st.session_state.pop("_pending_root")
if "root" not in st.session_state:
    pr = load_prefs().get("root")
    st.session_state["root"] = pr if pr and Path(pr).expanduser().is_dir() else os.getcwd()
if "cfg" not in st.session_state:
    st.session_state.cfg = defaults()
    # load the last started config of the folder if there is one
    last = root() / "rapod_gui_last.yaml"
    if last.exists():
        try:
            st.session_state.cfg = from_yaml_dict(yaml.safe_load(last.read_text()))
        except Exception:
            pass
c = st.session_state.cfg

# =============================================================================
# sidebar: folder, load / save
# =============================================================================
with st.sidebar:
    st.title("RAPOD4")
    st.caption("Mechanism reduction with Optima++ or standalone Cantera")
    st.text_input("Working folder (Optima++ root)", key="root",
                  help="An Optima++ installation (bin/Release/OptimaPP, mechanisms/, xml/), or "
                       "for the standalone backend any folder with mechanisms/ and xml/. "
                       "Remembered for the next session and saved in the job files (optima_root).")
    if root().is_dir():
        save_prefs(root=str(root().resolve()))
    else:
        st.error("This folder does not exist.")
    BACKENDS = ["auto", "optima", "cantera"]
    c["backend"] = st.selectbox(
        "Simulation backend", BACKENDS,
        index=BACKENDS.index(c.get("backend", "auto")) if c.get("backend") in BACKENDS else 0,
        format_func={"auto": "auto (Optima++ if found, else Cantera)", "optima": "Optima++",
                     "cantera": "standalone Cantera"}.get,
        help="Standalone Cantera reads the XML files and simulates shock tube / RCM ignition "
             "delays, JSRs and laminar flame speeds itself; no Optima++ needed.")
    ok_root = optima_path(c).exists()
    RUN = "Optima++" if backend_of(c) == "optima" else "Cantera"
    if backend_of(c) == "optima":
        st.markdown("✅ Optima++ found" if ok_root else "⚠️ Optima++ executable not found")
    else:
        st.markdown("✅ Standalone Cantera backend" + (" (Optima++ not found)" if not ok_root
                                                       and c["backend"] == "auto" else ""))

    st.divider()
    st.subheader("Configuration file")
    cfgs = list_files(".", "*.yaml") + list_files(".", "*.yml") + list_files(".", "jobs*.csv")
    sel = st.selectbox("Load", ["—"] + cfgs)
    if st.button("Load selected", disabled=sel == "—"):
        p = root() / sel
        try:
            if sel.endswith(".csv"):
                # legacy RAPOD3 jobs.csv
                df = pd.read_csv(p, sep=";", dtype=str).fillna("")
                f = df.iloc[0]
                d = {"name": f["NAME"], "mechanism": f["MECHANISM"], "solver": f["SOLVER"],
                     "threads": int(float(f["THREADS"] or 8)),
                     "max_evaluations": int(float(f["MMAX"] or 12)),
                     "target_species": [], "targets": []}
                tol = "0.05"
                for _, r in df.iterrows():
                    if r["XML"].strip():
                        tol = r["ETOL"] or tol          # empty ETOL: same as the row above
                        d["targets"].append({"xml": r["XML"], "points": r["POINTS"],
                                             "tolerance": tol})
                        d["target_species"] += [s for s in rapod4._species_list(r["ISPEC"])
                                                if s not in d["target_species"]]
                st.session_state.cfg = from_yaml_dict(d)
            else:
                st.session_state.cfg = from_yaml_dict(yaml.safe_load(p.read_text()))
            jr = st.session_state.cfg.get("optima_root")
            if jr and Path(jr).expanduser().is_dir() and \
                    Path(jr).expanduser().resolve() != root().resolve():
                st.session_state["_pending_root"] = str(Path(jr).expanduser())
            st.rerun()
        except Exception as e:
            st.error(f"Could not load: {e}")
    save_name = st.text_input("Save as", value=f"rapod_{c['name']}.yaml")
    if st.button("Save configuration"):
        (root() / save_name).write_text(yaml.safe_dump(to_yaml_dict(c), sort_keys=False))
        st.success(f"Saved {root() / save_name} (with the working folder and backend)")

# =============================================================================
# main tabs
# =============================================================================
tab_guide, tab_setup, tab_targets, tab_pts, tab_pipe, tab_adv, tab_tools, tab_run, tab_res = st.tabs(
    ["📖 Guide", "⚙️ Mechanism & species", "🎯 Targets", "🧮 Point selection", "🧪 Reduction methods",
     "🔧 Advanced", "🛠 Tools", "▶️ Run", "📊 Results"])


def stage_box():
    """Bordered container for one reduction stage (plain container on old Streamlit)."""
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()

# --------------------------------------------------------------- setup tab
with tab_setup:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Mechanism")
        mechs = list_files("mechanisms", "*.inp")
        if backend_of(c) == "cantera":
            mechs += list_files("mechanisms", "*.yaml")
        if c["mech"] and c["mech"] not in mechs:
            mechs = [c["mech"]] + mechs
        c["mech"] = st.selectbox("Mechanism file (mechanisms/*.inp, *.yaml standalone)",
                                 mechs or [""],
                                 index=(mechs.index(c["mech"]) if c["mech"] in mechs else 0))
        species: list[str] = []
        if c["mech"] and (root() / c["mech"]).exists():
            mp = root() / c["mech"]
            species = mech_species(str(mp), mp.stat().st_mtime)
            st.caption(f"{len(species)} species, {mp.stat().st_size / 1e6:.2f} MB")
        trans = [""] + [f for f in list_files("mechanisms", "*")
                        if "tran" in Path(f).name.lower() and not Path(f).name.lower().endswith(".md")]
        if c["tran"] and c["tran"] not in trans:      # e.g. a file outside mechanisms/
            trans.insert(1, c["tran"])
        c["tran"] = st.selectbox("Transport file (only needed for flames)", trans,
                                 index=trans.index(c["tran"]) if c["tran"] in trans else 0)
        c["name"] = st.text_input("Job name", c["name"],
                                  help="Results go to rapod/<name>/ (Optima++ runs: outputs/<name>_*.opp)")
        cc1, cc2 = st.columns(2)
        c["solver"] = cc1.selectbox("Default solver (can be set per dataset)", SOLVERS,
                                    index=SOLVERS.index(c["solver"]) if c["solver"] in SOLVERS else 0,
                                    disabled=backend_of(c) == "cantera",
                                    help="Optima++ backend only; standalone runs use Cantera")
        c["threads"] = cc2.number_input("Threads", 1, 128, int(c["threads"]),
                                        help="Parallel simulations (Optima++ THREAD_LIMIT or "
                                             "Cantera worker processes)")

    with col2:
        st.subheader("Species")
        opts = species or sorted(set(c["target_species"]) | set(c["keep_species"]))
        dropped = [x for x in list(c["target_species"]) + list(c["keep_species"]) if x not in opts]
        if dropped:
            st.warning("Not in this mechanism, removed from the selection: " + ", ".join(dropped))
        c["target_species"] = st.multiselect(
            "Target species (graph search starts here)", opts,
            default=[s for s in c["target_species"] if s in opts],
            help="Typically: fuel, O2 and key radicals (OH, HO2, H) or measured species")
        c["keep_species"] = st.multiselect(
            "Always keep", opts, default=[s for s in c["keep_species"] if s in opts],
            help="Bath gases are kept automatically if they are in the initial mixture")
        with st.expander("Keep rule — protect a whole sub-mechanism (e.g. the fuel's)",
                         expanded=bool(c["keep_min_C"] or c["keep_regex"])):
            k1, k2, k3 = st.columns(3)
            c["keep_min_C"] = k1.number_input("C atoms ≥ (0 = off)", 0, 50, int(c["keep_min_C"]))
            c["keep_max_C"] = k2.number_input("C atoms ≤ (0 = no limit)", 0, 50, int(c["keep_max_C"]))
            c["keep_min_O"] = k3.number_input("O atoms ≥", 0, 20, int(c["keep_min_O"]))
            c["keep_regex"] = st.text_input("and/or species name regex", c["keep_regex"],
                                            help="e.g. ^NC5H11OH$|C5H10OH|C5OHKET")
            c["keep_follow"] = st.toggle(
                "Follow their dependencies (start the graph search from them too)",
                bool(c["keep_follow"]),
                help="Off: the species are kept, their partners only if the targets need them. "
                     "On: their reactions stay complete - safest for optimization, but much larger.")
            if species and (c["keep_min_C"] or c["keep_regex"]):
                comp = mech_composition(str(mp), mp.stat().st_mtime)
                kept = keep_rule_species(c, species, comp)
                st.caption(f"**{len(kept)} species** match: " + ", ".join(kept[:40])
                           + (" …" if len(kept) > 40 else ""))
            c["sel"] = st.toggle(
                "Selective reduction: reduce this sub-mechanism to what the fuel needs",
                bool(c["sel"]),
                help="The rule above only gives CANDIDATES. The core is scored from the fuel "
                     "and bisected on its own threshold (base chemistry complete), then the base "
                     "chemistry is reduced around the kept core. Reactions of core species are "
                     "never pruned. Usually the smallest mechanism that keeps the fuel chemistry.")
            if c["sel"]:
                s1, s2, s3 = st.columns(3)
                c["sel_sources"] = s1.multiselect(
                    "Core sources (fuel)", opts, default=[x for x in c["sel_sources"] if x in opts],
                    help="Empty: the target species that match the rule (usually the fuel)")
                c["sel_eps"] = s2.text_input("Core threshold", str(c["sel_eps"]),
                                             help="'auto' = bisection; or a number, e.g. 1e-3")
                c["sel_share"] = s3.number_input(
                    "Error share of core", 0.05, 1.0, float(c["sel_share"]), step=0.05,
                    help="The core stage may use this fraction of each tolerance; the rest "
                         "is left for the base reduction")
                s4, s5 = st.columns(2)
                c["sel_max"] = s4.number_input(f"Max. {RUN} runs (core)", 2, 50, int(c["sel_max"]))
                c["sel_protect_rx"] = s5.toggle("Protect core reactions from pruning",
                                                bool(c["sel_protect_rx"]))
                c["sel_core_src"] = st.toggle(
                    "Base search also starts from the core (larger, more conservative)",
                    bool(c["sel_core_src"]),
                    help="Off: base chemistry is reduced from the targets only, the core is just "
                         "protected (smallest). On: everything the kept core reacts with is "
                         "retained at the base threshold too.")

    st.subheader("Accuracy")
    a1, a2 = st.columns([2, 1])
    metrics = list(METRIC_INFO)
    c["metric"] = a1.selectbox("Default error metric (can be set per dataset)", metrics, index=metrics.index(c["metric"]),
                               format_func=lambda m: f"{m}: {METRIC_INFO[m]}")
    c["tolerance"] = a2.number_input("Default tolerance", 0.0, 100.0, float(c["tolerance"]),
                                     step=0.01, format="%.3f",
                                     help="0.05 = 5 % for the relative metric")
    c["floor"] = st.number_input(
        "Species error floor (fraction of the species' maximum in the dataset)", 0.0, 0.5,
        float(c.get("floor", 0.0)), step=0.01, format="%.3f",
        help="Species profiles (JSR, flow reactor): values below floor x the largest value of that "
             "species over the dataset's points are compared on an absolute scale, so trace "
             "amounts at unreactive temperatures do not dominate the error. 0.02 is a good "
             "start; 0 = off.")

# ------------------------------------------------------------- targets tab
with tab_targets:
    st.subheader("Experimental conditions to preserve")
    xmls = list_files("xml", "*.xml")
    infos = []
    for x in xmls:
        p = root() / x
        i = xml_info(str(p), p.stat().st_mtime)
        infos.append({"xml": x, "type": i["type"], "points": i["points"], "T range": i["T"],
                      "p range": i["p"]})
    left, right = st.columns([3, 2])
    with right:
        st.markdown("**Available XML files** (`xml/`)")
        if infos:
            info_df = pd.DataFrame(infos)
            pick = st.dataframe(info_df, hide_index=True, height=420,
                                on_select="rerun", selection_mode="multi-row")
            rows = pick.selection.rows if pick is not None else []
            if st.button(f"➕ Add {len(rows)} selected", disabled=not rows):
                new = [{"use": True, "xml": info_df.iloc[r]["xml"], "points": "all",
                        "tolerance": float(c["tolerance"]),
                        "metric": suggest_metric(info_df.iloc[r]["type"]),
                        "solver": "default", "species": ""}
                       for r in rows
                       if info_df.iloc[r]["xml"] not in set(c["targets"]["xml"])]
                c["targets"] = pd.concat([c["targets"], pd.DataFrame(new)], ignore_index=True)
                st.rerun()
        else:
            st.info("No xml/ folder found in the root folder.")
    with left:
        st.markdown("**Targets used in the reduction**")
        tdf = c["targets"].copy()
        if len(tdf):
            tdf["datapoints"] = [rapod4.count_points(str(root() / x)) if (root() / str(x)).exists()
                                 else 0 for x in tdf["xml"]]
        else:
            tdf["datapoints"] = []
        edited = st.data_editor(
            tdf, num_rows="dynamic", hide_index=True, key="tedit",
            column_config={
                "use": st.column_config.CheckboxColumn("use", default=True, width="small"),
                "xml": st.column_config.SelectboxColumn(
                    "XML file", options=sorted(set(xmls) | set(map(str, c["targets"]["xml"]))), required=True),
                "points": st.column_config.TextColumn("points", default="all",
                                                      help="all, or e.g. 1,5,7 or 1-4"),
                "tolerance": st.column_config.NumberColumn("tolerance", format="%.3f",
                                                           default=float(c["tolerance"])),
                "metric": st.column_config.SelectboxColumn(
                    "metric", options=["default", "relative", "log", "errf"], default="default",
                    help="default = the global metric. Suggested: relative for IDT and flame speed, "
                         "log for species concentrations"),
                "solver": st.column_config.SelectboxColumn(
                    "solver", options=["default"] + SOLVERS, default="default",
                    help="default = the solver on the Mechanism & species tab. Datasets with "
                         "different solvers run as separate MECHTEST blocks of the same "
                         "Optima++ run (e.g. OS for shock tube/RCM/JSR, ZRK for flames). "
                         "Ignored by the standalone Cantera backend."),
                "species": st.column_config.TextColumn("extra target species",
                                                       help="Comma separated, this dataset only"),
                "datapoints": st.column_config.NumberColumn("datapoints in file", disabled=True),
            })
        c["targets"] = edited.drop(columns=["datapoints"], errors="ignore")
        n_sim = 0
        for _, r in c["targets"].iterrows():
            if r.get("use", True) and (root() / str(r["xml"])).exists():
                try:
                    n_sim += len(rapod4._parse_points(r["points"], rapod4.count_points(
                        str(root() / str(r["xml"])))))
                except Exception:
                    pass
        st.caption(f"{n_sim} simulations per {RUN} run")

# --------------------------------------------------- reduction methods tab
with tab_pipe:
    pipeline_line = st.empty()              # filled after the stage widgets (current values)
    st.caption("The stages run in this order. Every stage validates its candidates with Optima++ "
               "against the targets; a later stage only removes more, never adds back.")

    with stage_box():
        st.markdown("#### ① Reference run and state sampling")
        st.caption("Always runs. The detailed mechanism is simulated at the targets; thermochemical "
                   "states are sampled from the saved profiles for the analysis of stage ②.")
        r1, r2, r3, r4 = st.columns(4)
        c["dT"] = r1.number_input("Sample every ΔT [K]", 1.0, 500.0, float(c["dT"]))
        c["log_t"] = r2.number_input("Log-spaced time points", 0, 500, int(c["log_t"]))
        c["max_pts"] = r3.number_input("Max. states per simulation", 5, 2000, int(c["max_pts"]))
        c["ckpt"] = r4.toggle("Reuse checkpoints", bool(c.get("ckpt", True)),
                              help="rapod/_checkpoints, keyed by mechanism + transport + target "
                                   "files/points/solvers: the reference run, graph scores and every "
                                   "evaluated candidate are reused by jobs that differ only in "
                                   "tolerances, methods or stage settings.")

    with stage_box():
        st.markdown("#### ② Species selection by graph analysis")
        st.caption("Always runs. Species are scored by how strongly the targets depend on them; "
                   "a threshold ε is bisected with validation runs. Fast and safe; the main reduction.")
        methods = list(METHOD_INFO)
        g1, g2 = st.columns([2, 1])
        c["method"] = g1.radio("Graph method", methods, index=methods.index(c["method"]),
                               format_func=lambda m: f"{m} — {METHOD_INFO[m]}")
        c["eps_start"] = g2.number_input("First threshold tried (ε, 0 = default)", 0.0, 1.0,
                                         float(c["eps_start"] or 0.0), format="%.4f",
                                         help="Typical: DRGEP 0.01, DRG 0.1, PFA 0.2. "
                                              "The bisection moves away from it anyway.")
        c["max_eval"] = g2.number_input(f"Max. {RUN} runs (threshold search)", 2, 100,
                                        int(c["max_eval"]))
        st.caption("Selective two-zone mode (fuel core first, then base chemistry): "
                   + ("**on**" if c["sel"] else "off")
                   + " — set in ⚙️ Mechanism & species → Keep rule.")

    with stage_box():
        st.markdown("#### ③ Error-based elimination (sensitivity analysis)")
        st.caption("Optional. Removes species the graph keeps but the targets do not need: each "
                   "candidate is removed on its own and ranked by the error it causes, then they are "
                   "removed together with bisection. Strong, but only as good as the targets: with "
                   "few targets use 'borderline'.")
        c["sa"] = st.toggle("Enable stage ③", bool(c["sa"]))
        e1, e2, e3, e4 = st.columns(4)
        c["sa_scope"] = e1.radio("Candidates", ["borderline", "all"],
                                 index=0 if c.get("sa_scope", "borderline") == "borderline" else 1,
                                 disabled=not c["sa"],
                                 help="borderline: graph score below ε × factor. all: every removable "
                                      "retained species (lowest scores first, up to Max. candidates)")
        c["sa_factor"] = e2.number_input("Borderline: score below ε ×", 1.0, 1000.0,
                                         float(c["sa_factor"]),
                                         disabled=not c["sa"] or c["sa_scope"] == "all")
        c["sa_max"] = e3.number_input("Max. candidates", 1, 2000, int(c["sa_max"]),
                                      disabled=not c["sa"],
                                      help=f"Each candidate costs 1 {RUN} run for ranking")
        c["sa_max_eval"] = e4.number_input(f"Max. {RUN} runs", 5, 5000,
                                           int(c.get("sa_max_eval", 200)), disabled=not c["sa"])
        c["sa_batch"] = st.toggle("Accumulate in batches with bisection (fewer runs)",
                                  bool(c.get("sa_batch", True)), disabled=not c["sa"])

    with stage_box():
        st.markdown("#### ④ Reaction pruning")
        st.caption("Optional, recommended. Removes reactions with a small contribution to every "
                   "retained species (bisection on the importance). Reactions of core species are "
                   "kept in selective mode.")
        p1, p2 = st.columns([1, 1])
        c["rxn"] = p1.toggle("Enable stage ④", bool(c["rxn"]))
        c["rxn_max"] = p2.number_input(f"Max. {RUN} runs", 2, 100, int(c["rxn_max"]),
                                       disabled=not c["rxn"])

    with stage_box():
        st.markdown("#### ⑤ Isomer lumping")
        st.caption("Optional. Merges interchangeable isomers outside the core into their most "
                   "abundant member (rates scaled by pool shares). Small gains after a good stage ②.")
        c["lump"] = st.toggle("Enable stage ⑤", bool(c.get("lump", False)))
        l1, l2, l3, l4 = st.columns(4)
        c["lump_max"] = l1.number_input(f"Max. {RUN} runs", 2, 50, int(c.get("lump_max", 8)),
                                        disabled=not c["lump"])
        c["lump_thermo"] = l2.number_input("Thermo tolerance (G/RT)", 0.1, 10.0,
                                           float(c.get("lump_thermo", 3.0)), disabled=not c["lump"])
        c["lump_share"] = l3.number_input("Share tolerance (ln)", 0.1, 5.0,
                                          float(c.get("lump_share", 0.7)), disabled=not c["lump"],
                                          help="0.7 = shares may vary by a factor 2 between datasets")
        c["lump_minC"] = l4.number_input("Min. C atoms", 1, 10, int(c.get("lump_minC", 2)),
                                         disabled=not c["lump"])
    on = ["① Reference + sampling", f"② {c['method']} species selection"
          + (" (selective: core, then base)" if c["sel"] else "")]
    if c["sa"]:
        on.append(f"③ error-based elimination ({c.get('sa_scope', 'borderline')})")
    if c["rxn"]:
        on.append("④ reaction pruning")
    if c.get("lump"):
        on.append("⑤ isomer lumping")
    pipeline_line.markdown("**Pipeline of this job:** " + "  →  ".join(on))

# ------------------------------------------------------------ advanced tab
with tab_adv:
    b3 = st.container()
    with b3:
        st.subheader("Time limits")
        t1, t2, t3 = st.columns(3)
        c["timeout"] = t1.number_input("Per candidate run [s] (0 = automatic)", 0, 10 ** 7,
                                       int(c["timeout"] or 0))
        c["timeout_factor"] = t2.number_input(
            "Automatic limit = reference run time ×", 1.5, 100.0, float(c["timeout_factor"]),
            disabled=bool(c["timeout"]),
            help="Over-reduced mechanisms can make a solver (especially flames) hang. "
                 "A run that exceeds the limit is stopped and counted as failed.")
        c["job_time_limit"] = t3.number_input(
            "Per single simulation [s] (0 = none)", 0, 10 ** 7, int(c.get("job_time_limit") or 0),
            help="A simulation over this limit is stopped and marked failed (reference: the point "
                 "is dropped; candidate: counts as failed). Optima++ TIME_LIMIT.")
        st.subheader("Optima++")
        no_opp = backend_of(c) != "optima"
        if no_opp:
            st.caption("Not used by the standalone Cantera backend (saved with the job anyway).")
        c["optima"] = st.text_input("Executable (relative to the working folder)", c["optima"],
                                    disabled=no_opp)
        c["settings_tag"] = st.text_input("SETTINGS_TAG (optional)", c["settings_tag"] or "",
                                          disabled=no_opp)
        c["keep_outputs"] = st.toggle("Keep the outputs/ folder of every run", bool(c["keep_outputs"]),
                                      disabled=no_opp)

    st.divider()
    st.subheader("Flame database (Zero-RK flames)")
    dbs = flame_dbs()
    opts_db = [""] + dbs + ([c["fdb"]] if c.get("fdb") and c["fdb"] not in dbs else [])
    f1, f2 = st.columns([1, 2])
    c["fdb"] = f1.selectbox(
        "Use flame database", opts_db, index=opts_db.index(c.get("fdb", "")) if c.get("fdb", "") in opts_db else 0,
        format_func=lambda x: x or "(none)",
        help="Zero-RK flame targets then run in a FLAME_DATABASE block: every flame starts from the "
             "closest stored solution (steady solver, seconds instead of a cold start). RAPOD4 works "
             "on a private copy, the database itself is not modified.")
    if c.get("fdb"):
        sf = root() / "ZRKFlameDatabases" / c["fdb"] / "solutions"
        n = len([l for l in sf.read_text().splitlines() if l.split()]) if sf.exists() else 0
        f2.caption(f"{n} stored flames in ZRKFlameDatabases/{c['fdb']}")
    with st.expander("Build a new flame database (seed flame + synthetic grid)",
                     expanded=bool(zrk_flame_targets(c)) and not c.get("fdb")):
        st.caption("Uses the laminar-flame-speed targets of the Targets tab to find the range of "
                   "conditions, writes synthetic grid xmls (xml_flamegrid/<name>/) covering it, and an "
                   "Optima++ input that solves one easy seed flame and then walks to every grid and "
                   "measured point. Needs a transport file covering every species.")
        lbv = [str(r["xml"]) for _, r in c["targets"].iterrows()
               if (root() / str(r["xml"])).exists() and rapod4.is_flame(str(root() / str(r["xml"])))] \
            if len(c["targets"]) else []
        g1, g2, g3, g5, g4 = st.columns(5)
        dbname = g1.text_input("Database name", value=(Path(c["mech"]).stem + "_flames")[:40] if c["mech"] else "flames")
        phistep = g2.number_input("φ grid step", 0.01, 0.5, 0.05, step=0.01)
        seedphi = g3.number_input("Seed φ", 0.5, 2.0, 1.1, step=0.05,
                                  help="Fast, slightly rich flames converge best from scratch")
        seedT = g5.number_input("Seed T [K] (0 = highest data T)", 0.0, 3000.0, 0.0, step=10.0,
                                help="A hotter seed converges more easily from scratch")
        nthr = g4.number_input("Threads (flames run 1 core each)", 1, 256, int(c["threads"]))
        st.caption(f"{len(lbv)} flame xml(s) on the Targets tab: {', '.join(Path(x).name for x in lbv) or '-'}")
        b1, b2 = st.columns(2)
        if b1.button("Write build input", disabled=not (lbv and c["mech"] and c["tran"])):
            cmd = [sys.executable, str(HERE / "flame_grid.py"), *lbv, "--mech", c["mech"], "--tran", c["tran"],
                   "--db", dbname, "--phi-step", str(phistep), "--seed-phi", str(seedphi),
                   "--threads", str(int(nthr))] + (["--seed-T", str(seedT)] if seedT > 0 else [])
            r = subprocess.run(cmd, cwd=root(), capture_output=True, text=True)
            st.session_state.fdb_msg = (r.stdout + r.stderr).strip()
        if st.session_state.get("fdb_msg"):
            st.code(st.session_state.fdb_msg, language=None)
        inp = root() / f"flamedb_{dbname}.opp"
        blog = root() / "rapod" / f"flamedb_{dbname}.log"
        bpid = root() / "rapod" / f"flamedb_{dbname}.pid"
        running = False
        if bpid.exists():
            try:
                running = pid_alive(int(bpid.read_text().strip()))
            except ValueError:
                pass
        if b2.button(f"Start building {dbname}", disabled=not inp.exists() or running):
            blog.parent.mkdir(exist_ok=True)
            with open(blog, "w") as fl:
                extra = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS \
                    else {"start_new_session": True}
                pr = subprocess.Popen([str(optima_path(c)), inp.name], cwd=root(), stdout=fl,
                                      stderr=subprocess.STDOUT, **extra)
            bpid.write_text(str(pr.pid))
            st.rerun()
        if blog.exists():
            lines = blog.read_text(errors="replace").splitlines()
            done = [l for l in lines if "succeeded" in l or "failed" in l]
            st.caption(("Running… " if running else "Last build: ") + f"{len(done)} flame jobs finished")
            st.code("\n".join((done or lines)[-15:]), language=None)

# ----------------------------------------------------------------- run tab
with tab_run:
    problems = check(c, species)
    pid = running_pid(c["name"])
    log = job_dir(c["name"]) / "gui_run.log"
    r1, r2, r3, r4 = st.columns([1, 1, 1, 3])
    resume = r4.checkbox(f"Resume (reuse finished {RUN} runs, e.g. the reference)",
                         value=(job_dir(c["name"]) / "evaluations.json").exists())
    analysis_only = r4.checkbox("Analysis only (reference run + species scores)")
    start = r1.button("▶️ Start", type="primary", disabled=bool(problems) or pid is not None)
    stop = r2.button("⏹ Stop", disabled=pid is None)
    r3.button("🔄 Refresh")

    if problems:
        for p in problems:
            st.warning(p)
    for w in solver_warnings(c):
        st.info(w)

    if start:
        jd = job_dir(c["name"])
        jd.mkdir(parents=True, exist_ok=True)
        cfg_file = jd / "config.yaml"
        cfg_file.write_text(yaml.safe_dump(to_yaml_dict(c), sort_keys=False))
        (root() / "rapod_gui_last.yaml").write_text(yaml.safe_dump(to_yaml_dict(c), sort_keys=False))
        cmd = [sys.executable, "-u", str(HERE / "rapod4.py"), str(cfg_file.relative_to(root()))]
        if resume:
            cmd.append("--resume")
        if analysis_only:
            cmd.append("--analysis-only")
        with open(log, "w") as fl:
            fl.write("$ " + " ".join(cmd) + "\n")
            fl.flush()
            extra = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS \
                else {"start_new_session": True}
            proc = subprocess.Popen(cmd, cwd=root(), stdout=fl, stderr=subprocess.STDOUT, **extra)
        (jd / "gui_run.pid").write_text(str(proc.pid))
        time.sleep(1)
        st.rerun()

    if stop and pid:
        stop_pid(pid)                            # also stops Optima++ and its solvers
        time.sleep(1)
        st.rerun()

    @st.fragment(run_every=3 if pid else None)
    def live_log():
        p = running_pid(c["name"])
        if p:
            st.info(f"Running (PID {p}) — the log refreshes every 3 s. You can close this page; "
                    "the run continues.")
        elif log.exists():
            txt = log.read_text(errors="replace")
            if "=== Final mechanism ===" in txt:
                st.success("Finished. See the Results tab.")
            elif txt.strip():
                st.warning("Not running. Last log below.")
        if log.exists():
            lines = log.read_text(errors="replace").splitlines()
            st.code("\n".join(lines[-60:]) or "(empty)", language=None)
        if p is None and pid is not None:
            st.rerun()

    live_log()

    with st.expander("Configuration that will be used (YAML)"):
        st.code(yaml.safe_dump(to_yaml_dict(c), sort_keys=False), language="yaml")

# ------------------------------------------------- point selection (Datared) + tools
DR_FEATURES = ["T", "p", "phi", "xfuel", "dil", "tres", "Exp"]
DR_FEATURE_HELP = {"T": "temperature (RCM: end of compression)", "p": "pressure [bar] (RCM: end of compression)",
                   "phi": "equivalence ratio", "xfuel": "fuel mole fraction", "dil": "diluent mole fraction",
                   "tres": "residence time [s] (JSR/PFR)", "Exp": "measured value (IDT [ms], speed, ...)"}
DR_SCALE = {"T": "rec", "p": "log", "phi": "log"}


@st.cache_data(show_spinner="Reading the XML files...")
def dr_table(files: tuple, mech: str, results: tuple, force: tuple, rootdir: str, stamp: tuple):
    import datared_xml as dxm
    return dxm.build_table(list(files), mech or None, list(results), list(force), Path(rootdir))


@st.cache_data(ttl=60, show_spinner=False)
def result_files(rootdir: str) -> list[str]:
    out = Path(rootdir) / "outputs"
    if not out.is_dir():
        return []
    return sorted(str(p.relative_to(rootdir)) for p in out.glob("*/*/mechTestResults*.csv"))


def tool_dir() -> Path:
    d = root() / "rapod" / "_tools"
    d.mkdir(parents=True, exist_ok=True)
    return d


def tool_running(key: str) -> int | None:
    f = tool_dir() / f"{key}.pid"
    if f.exists():
        try:
            pid = int(f.read_text().strip())
        except ValueError:
            return None
        if pid_alive(pid):
            if not WINDOWS:
                try:
                    if os.waitpid(pid, os.WNOHANG)[0] == pid:
                        return None
                except ChildProcessError:
                    pass
            return pid
    return None


def tool_launch(key: str, cmd: list[str]):
    d = tool_dir()
    with open(d / f"{key}.log", "w") as fl:
        fl.write("$ " + " ".join(cmd) + "\n")
        fl.flush()
        extra = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS \
            else {"start_new_session": True}
        proc = subprocess.Popen(cmd, cwd=root(), stdout=fl, stderr=subprocess.STDOUT, **extra)
    (d / f"{key}.pid").write_text(str(proc.pid))
    time.sleep(1)
    st.rerun()


def tool_log(key: str, tail: int = 40) -> str:
    """Live log of a background tool; returns the whole log text once it has finished."""
    pid = tool_running(key)
    log = tool_dir() / f"{key}.log"

    @st.fragment(run_every=3 if pid else None)
    def _show():
        p = tool_running(key)
        if p:
            st.info(f"Running (PID {p}), the log refreshes every 3 s.")
            if st.button("⏹ Stop", key=f"stop_{key}"):
                stop_pid(p)
                time.sleep(1)
                st.rerun()
        if log.exists():
            st.code("\n".join(log.read_text(errors="replace").splitlines()[-tail:]) or "(empty)",
                    language=None)
        if p is None and pid is not None:
            st.rerun()

    _show()
    return log.read_text(errors="replace") if log.exists() and pid is None else ""


def selection_to_targets(sel, kinds: dict, c: dict, dxm) -> pd.DataFrame:
    rows = []
    for (path, x), g in sel.groupby(["Path", "Xmlid"], sort=True):
        kind = kinds.get(x, "")
        rows.append({"use": True, "xml": f"{path}{x}.xml",
                     "points": dxm._ranges(g["Point"].astype(int)),
                     "tolerance": float(c["tolerance"]),
                     "metric": "log" if kind in ("jsr", "pfr") else "relative",
                     "solver": "OS" if (kind == "idt_rcm" and c["solver"] != "OS") else "default",
                     "species": ""})
    return pd.DataFrame(rows, columns=["use", "xml", "points", "tolerance", "metric", "solver", "species"])


def points_tab():
    st.subheader("Point selection (Datared)")
    st.caption("Reads the XML files directly and picks a representative subset of their datapoints: "
               "k-medoids clustering in condition space (T, p, φ, ...), so the chosen points cover "
               "the whole range of conditions with far fewer simulations. The result goes straight "
               "into the Targets tab, or into an Optima++ optimization block.")
    if not st.toggle("Enable point selection", key="dr_on",
                     help="Loads the XML files and scikit-learn. Off by default so the page starts quickly."):
        return
    try:
        import datared_xml as dxm
        import datared_core as dcore
    except Exception as e:                                   # missing scikit-learn / scipy
        st.error(f"Datared could not be loaded: {e}\n\nInstall it with: pip install scikit-learn scipy")
        return

    avail = list_files("xml", "*.xml") + list_files("xml_synth", "*/*.xml")
    if not avail:
        st.info("No xml/ folder found in the root folder.")
        return
    if "dr_files" not in st.session_state:
        st.session_state.dr_files = [x for x in avail if x.startswith("xml/") and "_mod." not in x]
    st.session_state.dr_files = [x for x in st.session_state.dr_files if x in avail]
    files = st.multiselect("Experiment files", avail, key="dr_files",
                           help="Files containing '_mod' are left out by default (usually near-copies). "
                                "xml_synth/ files hold placeholder values: not meaningful for weighted mode.")
    if not files:
        st.info("Select at least one XML file.")
        return

    cA, cB, cC = st.columns([2, 2, 1])
    use_mech = cA.checkbox("RCM at end-of-compression conditions",
                           value=bool(c["mech"] and (root() / c["mech"]).exists()),
                           disabled=not (c["mech"] and (root() / c["mech"]).exists()),
                           help="Uses the mechanism of the Mechanism & species tab (isentropic compression, "
                                "also supplies compositions of species missing from the files). "
                                "Off: initial T, p of the RCM files.")
    res_opts = result_files(str(root()))
    results = cB.multiselect("Optima++ results (errors per point, optional)", res_opts,
                             help="mechTestResults*.csv of a MECHTEST run of the detailed mechanism. "
                                  "Needed for weighted mode.")
    force_txt = cC.text_input("Always keep", "", help="Space separated: FILE or FILE:points, e.g. HPST_phi10p15:1,8")

    mech_full = str(root() / c["mech"]) if use_mech else ""
    stamp = tuple((root() / f).stat().st_mtime for f in files) + tuple(
        (root() / r).stat().st_mtime for r in results)
    try:
        df = dr_table(tuple(str(root() / f) for f in files), mech_full,
                      tuple(str(root() / r) for r in results), tuple(force_txt.split()), str(root()), stamp)
    except Exception as e:
        st.error(f"Could not read the files: {e}")
        return
    kinds = dict(zip(df["Xmlid"], df["Kind"]))
    st.caption(f"{len(df)} datapoints in {df['Xmlid'].nunique()} files: "
               + ", ".join(f"{k} {n}" for k, n in df["Kind"].value_counts().items()))

    avail_feat = [f for f in DR_FEATURES if f in dxm.feature_columns(df)]
    st.markdown("**Selection settings**")
    s1, s2, s3 = st.columns([3, 2, 2])
    feats = s1.multiselect("Condition features", avail_feat,
                           default=[f for f in ("T", "p", "phi") if f in avail_feat], key="dr_feats",
                           help="; ".join(f"{k}: {v}" for k, v in DR_FEATURE_HELP.items()))
    discrete = s2.multiselect("Keep apart (discrete)", ["Kind", "Xmlid"], default=["Kind"], key="dr_disc",
                              help="Kind: shock tube / RCM / JSR are separated by a distance penalty. "
                                   "Xmlid: also separate every file.")
    mode_lbl = s3.radio("Mode", ["Coverage (medoids)", "Weighted (optimization)"], key="dr_mode",
                        help="Coverage: k points covering the conditions, weights are not meaningful "
                             "(reduction, screening). Weighted: Datared weights that reproduce the error "
                             "function, needs the Optima++ results.")
    mode = "medoids" if mode_lbl.startswith("Coverage") else "weighted"
    if mode == "weighted" and not results:
        st.warning("Weighted mode needs Optima++ results (errors per point); without them all errors are 1.")
    scales = {}
    if feats:
        sc_cols = st.columns(len(feats))
        for col, f in zip(sc_cols, feats):
            scales[f] = col.selectbox(f"{f} scale", ["lin", "rec", "log"],
                                      index=["lin", "rec", "log"].index(DR_SCALE.get(f, "lin")), key=f"dr_sc_{f}")
    k = st.slider("Number of points (k)", 2, max(3, len(df)), min(30, len(df)), key="dr_k")
    with st.expander("Advanced"):
        a1, a2, a3 = st.columns(3)
        engine_lbl = a1.selectbox("Clustering", ["True k-medoids (FasterPAM)", "KMeans + nearest point (fast)"])
        onehot = a2.slider("Discrete mismatch distance", 0.0, 3.0, 0.7, 0.05,
                           help="Continuous features span 0-1. Larger: kinds/files are kept more separate.")
        stratified = a3.checkbox("Cluster each discrete group separately")
        sorter, rule = "ErrF", "median"
        if mode == "weighted":
            sorter = a1.selectbox("Selection parameter", ["ErrF"] + [f for f in feats if f != "ErrF"])
            rule = a2.selectbox("Rule inside a cluster", ["median", "max", "min", "mean", "middle", "all_three"])
    engine = dcore.ENGINE_PAM if engine_lbl.startswith("True") else dcore.ENGINE_KMEANS
    if not feats:
        st.info("Select at least one condition feature.")
        return
    mapped, ptypes = dxm.parse_features(",".join(f"{f}:{scales[f]}" for f in feats), df)
    if not mapped:
        st.warning("None of the chosen features has values in these files.")
        return
    work = dxm.prepare(df, mapped)
    sig = repr((files, mech_full, results, force_txt, mapped, ptypes, discrete, mode, k, engine_lbl, onehot,
                stratified, sorter, rule))

    b1, b2 = st.columns([1, 1])
    run_sel = b1.button("🎯 Select points", type="primary")
    with b2.expander("Scan k (how many points are enough?)"):
        z1, z2, z3 = st.columns(3)
        k0 = z1.number_input("k from", 2, len(df), min(10, len(df)))
        k1 = z2.number_input("k to", 2, len(df), min(60, len(df)))
        kst = z3.number_input("step", 1, 100, 10)
        if st.button("Scan"):
            rows, bar = [], st.progress(0.0)
            ks = list(range(int(k0), int(k1) + 1, int(kst)))
            for i, kk in enumerate(ks):
                r = dxm.select(work, mapped, ptypes, discrete, kk, mode, engine, onehot, stratified, sorter, rule)
                rows.append({"k": kk, "points": len(r["sel"]), "energy fitness": r["energy"],
                             "condition space kept %": (1 - r["Emax"]) * 100, "EW-RMSD": r["rmsd"]})
                bar.progress((i + 1) / len(ks))
            bar.empty()
            st.session_state.dr_scan = pd.DataFrame(rows)
        if "dr_scan" in st.session_state:
            sc = st.session_state.dr_scan
            st.dataframe(sc.round(4), hide_index=True)
            st.line_chart(sc.set_index("k")[["energy fitness"]])
            st.caption("energy fitness 1.0 = the selection has the same distribution as all points; "
                       "pick the k where it flattens out.")

    if run_sel:
        r = dxm.select(work, mapped, ptypes, discrete, int(min(k, len(work))), mode, engine, onehot,
                       stratified, sorter, rule)
        sel = r["sel"].merge(df[["ID"] + [f for f in DR_FEATURES if f in df.columns]], on="ID", how="left")
        st.session_state.dr_res = dict(sig=sig, r=r, sel=sel, kinds=kinds, df=df, mode=mode)
        st.session_state.pop("dr_msg", None)

    res = st.session_state.get("dr_res")
    if st.session_state.get("dr_msg"):
        st.success(st.session_state.dr_msg)
    if not res:
        return
    if res["sig"] != sig:
        st.warning("The settings changed since this selection: press **Select points** again.")
    r, sel = res["r"], res["sel"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected points", f"{len(sel)} / {len(res['df'])}")
    m2.metric("Energy fitness", f"{r['energy']:.4f}")
    m3.metric("Condition space kept", f"{(1 - r['Emax']) * 100:.1f} %")
    m4.metric("EW-RMSD", f"{r['rmsd']:.4f}")
    per = (sel.groupby(["Path", "Xmlid"]).agg(kind=("Type", "first"), n=("Point", "size"),
                                              points=("Point", lambda s: dxm._ranges(s.astype(int))))
           .reset_index())
    per["xml"] = per["Path"] + per["Xmlid"] + ".xml"
    miss = sorted(set(res["df"]["Xmlid"]) - set(sel["Xmlid"]))
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(per[["xml", "kind", "n", "points"]], hide_index=True, height=340)
        if miss:
            st.caption("Files without a selected point: " + ", ".join(miss) +
                       ". Use 'Always keep' or a larger k if they matter.")
    with right:
        axes = [f for f in feats if f in res["df"].columns]
        if len(axes) >= 2:
            ax_x = st.selectbox("x", axes, index=0, key="dr_ax")
            ax_y = st.selectbox("y", axes, index=1, key="dr_ay")
            allp = res["df"][[ax_x, ax_y]].copy()
            allp["set"] = "all points"
            selp = sel[[ax_x, ax_y]].copy()
            selp["set"] = "selected"
            st.scatter_chart(pd.concat([allp, selp]).dropna(), x=ax_x, y=ax_y, color="set")

    st.markdown("**Use the selection**")
    u1, u2, u3 = st.columns(3)
    new_t = selection_to_targets(sel, res["kinds"], c, dxm)
    if u1.button("Replace the targets with this selection", help="Targets tab: all rows are replaced"):
        c["targets"] = new_t
        st.session_state.pop("tedit", None)
        st.session_state.dr_msg = f"{len(new_t)} files / {len(sel)} points are now the targets."
        st.rerun()
    if u2.button("Add / update in the targets", help="Rows of the same files are replaced, others kept"):
        old = c["targets"]
        old = old[~old["xml"].isin(set(new_t["xml"]))] if len(old) else old
        c["targets"] = pd.concat([old, new_t], ignore_index=True)
        st.session_state.pop("tedit", None)
        st.session_state.dr_msg = f"{len(new_t)} files / {len(sel)} points added to the targets."
        st.rerun()
    u3.download_button("Optima++ block (NAME / POINT_WEIGHTS / VALIDATE)",
                       dxm.optima_block(r, res["df"], res["mode"] == "weighted"),
                       file_name="datared_optima_block.txt")
    d1, d2 = st.columns(2)
    d1.download_button("RAPOD4 targets (YAML)", dxm.rapod_block(sel, res["kinds"]),
                       file_name="datared_targets.yaml")
    d2.download_button("Point table (CSV, for Datared_gui)", res["df"].drop(columns=["ID"]).to_csv(sep=";", index=False),
                       file_name="datared_points.csv")


def tools_tab():
    st.subheader("Helper tools")
    st.caption("The command line helpers of this folder, started from here. They run in the background; "
               "the log is shown below each one.")

    with st.expander("Synthetic targets (condition grids from real files)", expanded=True):
        st.caption("For every real file an evenly spaced condition grid is written to xml_synth/<set>/ "
                   "(placeholder values, only for reduction). RCM files become constant-volume ignition "
                   "at end-of-compression conditions.")
        real = list_files("xml", "*.xml")
        sy_files = st.multiselect("Real files", real, key="sy_files")
        y1, y2, y3, y4 = st.columns(4)
        sy_set = y1.text_input("Set name", "synth", key="sy_set")
        sy_dT = y2.number_input("IDT temperature step [K]", 5.0, 500.0, 50.0, key="sy_dT")
        sy_dJ = y3.number_input("JSR temperature step [K]", 5.0, 500.0, 50.0, key="sy_dJ")
        sy_m = y4.number_input("Margin [K]", 0.0, 200.0, 25.0, key="sy_m")
        ok = bool(sy_files and c["mech"] and (root() / c["mech"]).exists() and sy_set.strip())
        if not c["mech"]:
            st.caption("Pick the mechanism on the Mechanism & species tab first.")
        if st.button("Create synthetic files", disabled=not ok or tool_running("synth") is not None):
            tool_launch("synth", [sys.executable, "-u", str(HERE / "synth_points.py"), "--mech", c["mech"],
                                  "--set", sy_set.strip(), "--dT-idt", str(sy_dT), "--dT-jsr", str(sy_dJ),
                                  "--margin", str(sy_m), *sy_files])
        txt = tool_log("synth")
        if txt and "targets:" in txt:
            lines = [ln for ln in txt.splitlines() if ln.startswith("  - {xml:")]
            if lines and st.button("Add the synthetic files to the targets"):
                try:
                    items = yaml.safe_load("targets:\n" + "\n".join(lines))["targets"]
                    new = pd.DataFrame([{"use": True, "xml": str(t["xml"]) + ".xml", "points": str(t["points"]),
                                         "tolerance": float(t.get("tolerance", c["tolerance"])),
                                         "metric": t.get("metric", "default"), "solver": "default",
                                         "species": ""} for t in items])
                    c["targets"] = pd.concat([c["targets"], new], ignore_index=True)
                    st.session_state.pop("tedit", None)
                    st.success(f"{len(new)} files added to the Targets tab.")
                except Exception as e:
                    st.error(f"Could not read the targets block: {e}")

    with st.expander("Validate reduced mechanisms (validate_pent.py)"):
        st.caption("Runs the pentanol validation sets with every listed mechanism (first row = detailed "
                   "reference) and prints the maximum deviation per dataset. Needs Optima++.")
        mechs = list_files("mechanisms", "*.inp")
        red = list_files("rapod", "*/mechanisms/*.inp")
        vt = st.data_editor(
            pd.DataFrame({"name": ["det"], "mechanism": [c["mech"] if c["mech"] in mechs else (mechs[0] if mechs else "")]}),
            num_rows="dynamic", hide_index=True, key="val_tab",
            column_config={"name": st.column_config.TextColumn("name", required=True),
                           "mechanism": st.column_config.SelectboxColumn("mechanism", options=mechs + red, required=True)})
        okv = len(vt) >= 1 and bool(vt["mechanism"].notna().all()) and bool(vt["name"].astype(str).str.strip().all())
        if st.button("Run validation", disabled=not okv or tool_running("validate") is not None):
            tool_launch("validate", [sys.executable, "-u", str(HERE / "validate_pent.py")] +
                        [f"{str(n).strip()}={m}" for n, m in zip(vt["name"], vt["mechanism"])])
        tool_log("validate", 60)

    with st.expander("Compare with the experiments (compare_exp.py)"):
        st.caption("After a validation run: mean |ln(sim/exp)| per dataset for each mechanism name.")
        runs = sorted(str(p.relative_to(root())) for p in (root() / "outputs").glob("validate*.opp")) \
            if (root() / "outputs").is_dir() else []
        e1, e2 = st.columns(2)
        run_dir = e1.selectbox("Validation run", runs or ["outputs/validate.opp"])
        names = e2.text_input("Mechanism names (comma separated)", "det")
        if st.button("Compare", disabled=not names.strip() or tool_running("compare") is not None):
            tool_launch("compare", [sys.executable, "-u", str(HERE / "compare_exp.py"), f"{run_dir}:{names.strip()}"])
        tool_log("compare", 60)


with tab_pts:
    points_tab()
with tab_tools:
    tools_tab()

# ------------------------------------------------------------- results tab
with tab_res:
    jobs = sorted(p.name for p in (root() / "rapod").glob("*") if p.is_dir()) \
        if (root() / "rapod").is_dir() else []
    if not jobs:
        st.info("No results yet.")
    else:
        job = st.selectbox("Job", jobs, index=jobs.index(c["name"]) if c["name"] in jobs else 0)
        jd = root() / "rapod" / job
        ev = jd / "evaluation_log.csv"
        if ev.exists():
            df = pd.read_csv(ev)
            st.subheader("Evaluated mechanisms")
            okd = df[df["ok"] == True]  # noqa: E712
            if len(okd):
                best = okd.sort_values(["n_species", "n_reactions"]).iloc[0]
                m1, m2, m3 = st.columns(3)
                m1.metric("Smallest passing mechanism", f"{int(best['n_species'])} species")
                m2.metric("Reactions", int(best["n_reactions"]))
                m3.metric("Max. error", f"{best['max_err']:.3g}")
            chart = df[["n_species", "max_err", "ok"]].copy()
            chart["result"] = chart["ok"].map({True: "passed", False: "failed"})
            chart["max_err"] = chart["max_err"].clip(upper=10)
            st.scatter_chart(chart, x="n_species", y="max_err", color="result",
                             x_label="species in mechanism", y_label="max. error (clipped at 10)")
            st.dataframe(df, hide_index=True)
        sc = sorted(jd.glob("species_scores_*.csv"))
        if sc:
            st.subheader("Species importance scores")
            s = pd.read_csv(sc[-1])
            s["score"] = s["score"].replace(float("inf"), 1e9)
            st.caption(f"{sc[-1].name} — score = largest threshold at which the species is kept "
                       "(1e9 = protected)")
            q = st.text_input("Filter species", "")
            st.dataframe(s[s["species"].str.contains(q, case=False, regex=False)] if q else s,
                         hide_index=True, height=300)
        # reduced mechanisms: <mech>_<method>[_sel]_<N>sp[_<job>].inp
        mechs = sorted((root() / "mechanisms").glob("*_DRG*sp*.inp")) + \
            sorted((root() / "mechanisms").glob("*_PFA_*sp*.inp")) + sorted(jd.glob("*.inp"))
        if mechs:
            st.subheader("Reduced mechanisms")
            for m in mechs:
                st.download_button(f"⬇️ {m.name}", m.read_bytes(), file_name=m.name,
                                   key=str(m))


# ------------------------------------------------------------------ guide tab
PRESETS = {
    "fuel": dict(title="🔬 Fuel pathways for optimization",
                 text="PFA, 2 % tolerance, fuel sub-mechanism protected by composition, "
                      "no reaction pruning, denser low-T sampling",
                 method="PFA", metric="relative", tolerance=0.02, sa=False, rxn=False, log_t=40,
                 species=["O2", "OH", "HO2", "H"], fuel_rule=True),
    "global": dict(title="🔥 Global properties (IDT, flame speed)",
                   text="DRGEP, 5 % tolerance, sensitivity stage on",
                   method="DRGEP", metric="relative", tolerance=0.05, sa=True, rxn=False, log_t=25,
                   species=["O2", "OH", "HO2", "H"], fuel_rule=False),
    "speciation": dict(title="🧪 Speciation (JSR, flow reactor)",
                       text="DRG, log metric with 0.1 tolerance, no pruning - add the measured "
                            "species per dataset in the Targets tab",
                       method="DRG", metric="log", tolerance=0.1, sa=False, rxn=False, log_t=25,
                       species=["O2", "OH", "HO2", "H"], fuel_rule=False),
    "cfd": dict(title="💨 Smallest mechanism (CFD)",
                text="DRGEP, 10 % tolerance, sensitivity stage and reaction pruning on",
                method="DRGEP", metric="relative", tolerance=0.10, sa=True, rxn=True, log_t=25,
                species=["O2", "OH", "HO2", "H"], fuel_rule=False),
}


def guess_fuel(c: dict, species: list[str], comp: dict) -> str | None:
    """Largest-carbon species among the targets and initial mixtures (by name in the xmls)."""
    cands = set(c["target_species"])
    for x in c["targets"]["xml"] if len(c["targets"]) else []:
        try:
            txt = (root() / str(x)).read_text(errors="replace")
            cands |= set(re.findall(r'preferredKey="([^"]+)"', txt))
        except OSError:
            pass
    best, bc = None, 0
    for sname in cands:
        e = comp.get(sname.upper(), {})
        if e.get("C", 0) > bc and sname in species:
            best, bc = sname, e.get("C", 0)
    return best


def apply_preset(key: str):
    pr = PRESETS[key]
    c["method"], c["metric"], c["tolerance"] = pr["method"], pr["metric"], pr["tolerance"]
    c["eps_start"] = {"DRG": 0.1, "PFA": 0.2, "DRGEP": 0.01}[pr["method"]]
    c["sa"], c["rxn"], c["log_t"] = pr["sa"], pr["rxn"], pr["log_t"]
    if len(c["targets"]):
        c["targets"]["tolerance"] = pr["tolerance"]
    msgs = []
    sp_all, comp = [], {}
    if c["mech"] and (root() / c["mech"]).exists():
        mp_ = root() / c["mech"]
        sp_all = mech_species(str(mp_), mp_.stat().st_mtime)
        comp = mech_composition(str(mp_), mp_.stat().st_mtime)
    fuel = guess_fuel(c, sp_all, comp) if sp_all else None
    add = [s for s in pr["species"] + ([fuel] if fuel else []) if s in sp_all]
    c["target_species"] = list(dict.fromkeys(list(c["target_species"]) + add))
    if pr["fuel_rule"] and fuel:
        e = comp.get(fuel.upper(), {})
        c["keep_min_C"] = c["keep_max_C"] = int(e.get("C", 0))
        c["keep_min_O"] = 1 if e.get("O", 0) else 0
        msgs.append(f"Keep rule set to C = {c['keep_min_C']}, O ≥ {c['keep_min_O']} (fuel: {fuel}).")
    elif not pr["fuel_rule"]:
        c["keep_min_C"] = c["keep_max_C"] = c["keep_min_O"] = 0
        c["keep_regex"] = ""
    st.session_state.preset_msg = f"Applied preset: {pr['title']}. " + " ".join(msgs)


with tab_guide:
    st.subheader("Quick start: pick your goal")
    st.caption("A preset sets the method, metric, tolerances, stages and suggested target species. "
               "Everything can be changed afterwards in the other tabs. Pick the mechanism and "
               "targets first so the fuel can be recognised.")
    cols = st.columns(len(PRESETS))
    for col, (k, pr) in zip(cols, PRESETS.items()):
        with col:
            st.markdown(f"**{pr['title']}**")
            st.caption(pr["text"])
            if st.button("Apply", key=f"preset_{k}"):
                apply_preset(k)
                st.rerun()
    if st.session_state.get("preset_msg"):
        st.success(st.session_state.preset_msg)
    st.divider()
    gp = HERE / "rapod_guide.md"
    if gp.exists():
        st.markdown(gp.read_text(encoding="utf-8"), unsafe_allow_html=True)
    else:
        st.info("rapod_guide.md not found next to rapod_gui.py.")
print(f"[rapod_gui] script finished after {time.time() - _T0:.1f} s", flush=True)
