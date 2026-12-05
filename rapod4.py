#!/usr/bin/env python3
"""
RAPOD4 - Reduction Algorithms Paired with Optima++ Data
=======================================================

Skeletal mechanism reduction driven by Optima++ (v2.5.x) simulations.

Workflow
--------
1. Reference run: the detailed mechanism is simulated with Optima++ MECHTEST
   at the selected experimental conditions (SAVE_STATES CSV, RESULTS_TO_XML).
2. Analysis: the saved thermochemical states (outputs/<input>/debug/states_*.csv)
   are sampled and evaluated with Cantera. A species-importance score is
   computed with one of the graph-based methods:
       DRG    - Directed Relation Graph (Lu & Law, 2005)
       DRGEP  - DRG with Error Propagation (Pepiot-Desjardins & Pitsch, 2008)
       PFA    - Path Flux Analysis, 2 generations (Sun et al., 2010)
   The score of a species is the largest threshold at which it would still be
   retained (max over all sampled states), so all thresholds can be explored
   without recomputing the graph.
3. Threshold search: the threshold is bisected; every candidate skeletal
   mechanism is built and simulated by Optima++ (MECHMOD REMOVE_SPECIES) and
   compared with the detailed mechanism. The smallest mechanism that meets the
   tolerance of every target dataset is kept.
4. (optional) Sensitivity analysis stage (DRGASA-like): borderline species are
   tried for removal one by one, ordered by the error their removal induces.
   Selective mode (selective.enabled): the keep rule only defines a CANDIDATE core
   (e.g. all C5 oxygenates). 3a: the core is scored from the fuel (core_sources)
   and bisected on its own threshold while the base chemistry is complete, using
   at most error_share x tolerance. 3b: the base chemistry is scored from the
   targets (plus the retained core if core_as_sources) and bisected as above,
   with the retained core protected. The result is the smallest mechanism that
   keeps the fuel chemistry the targets actually use.
5. (optional) Reaction pruning: reactions whose normalized contribution to the
   production/consumption of every retained species stays below a threshold are
   removed (MECHMOD REMOVE_REACTION), again with bisection + validation.
6. (optional) Isomer lumping (lumping.enabled): isomers (same composition, similar
   thermo, not protected, not core) are merged into their most abundant member. The
   rate of every reaction consuming a lumped member is scaled by the member's mean
   share of the lumped pool (from the sampled states); identical reactions become
   duplicates. Groups are added in order of increasing importance, with bisection +
   validation. The result is written with Cantera (write_chemkin).

Checkpoints (checkpoints: true, default): the reference run, the graph scores and every
candidate evaluation are stored in rapod/_checkpoints under a key made of the mechanism,
transport file, target xml files (content), points and solvers. Any later job with the
same key - other tolerances, methods, selective settings, names - reuses them instead
of running Optima++ again.

Usage
-----
    python3 rapod4.py rapod.yaml            # new YAML configuration
    python3 rapod4.py jobs.csv              # legacy RAPOD3 jobs.csv also works
    python3 rapod4.py rapod.yaml --resume   # reuse finished Optima++ runs
    python3 rapod4.py rapod.yaml --analysis-only
    python3 rapod4.py rapod.yaml --root /path/to/OptimaPP     # Optima++ installation
    python3 rapod4.py rapod.yaml --backend cantera            # no Optima++ needed

Backends (backend: in the config, or --backend):
    optima   Optima++ runs every simulation (MECHTEST / MECHMOD), as before.
    cantera  standalone: the reducer reads the XML files, builds the candidate
             mechanisms and simulates them with Cantera (rapod_standalone.py).
             Shock tube / RCM ignition delays, JSR and laminar flame speeds.
    auto     (default) optima when the Optima++ executable is found, else cantera.

Paths in the config are relative to the working folder: the Optima++ root given
with --root / optima_root, otherwise the folder rapod4 is started from.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import cantera as ct
except ImportError:  # pragma: no cover
    sys.exit("Cantera is required (pip install cantera).")

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

try:
    import scipy.sparse as sp
except ImportError:  # pragma: no cover
    sp = None

ct.suppress_thermo_warnings()

METHODS = ("DRG", "DRGEP", "PFA")


# =============================================================================
# Configuration
# =============================================================================
@dataclass
class Target:
    xml: str                 # path to the RKD xml file
    points: list[int]        # selected datapoints
    tolerance: float = 0.05  # allowed deviation from the detailed mechanism
    species: list[str] = field(default_factory=list)  # extra target species
    metric: str | None = None  # relative | log | errf; None = global setting
    solver: str | None = None  # OS | cantera | ZRK | FM; None = global setting

    @property
    def xml_id(self) -> str:
        return Path(self.xml).stem


@dataclass
class Config:
    name: str
    mech_file: str
    tran_file: str | None = None
    solver: str = "OS"
    threads: int = 4
    optima: str = "./bin/Release/OptimaPP"
    backend: str = "auto"            # auto | optima | cantera (standalone)
    optima_root: str | None = None   # Optima++ installation (working folder of the job)
    settings_tag: str | None = None
    sigma_file: str | None = None
    extra_mechtest_lines: list[str] = field(default_factory=list)
    targets: list[Target] = field(default_factory=list)
    target_species: list[str] = field(default_factory=list)
    keep_species: list[str] = field(default_factory=list)
    # composition rule: protect every species with >= keep_min_C carbon and >= keep_min_O oxygen
    # atoms (0 = rule off); keep_regex: protect species whose name matches this regex
    keep_min_C: int = 0
    keep_min_O: int = 0
    keep_max_C: int = 0               # 0 = no upper limit
    keep_as_sources: bool = False     # also start the graph search from keep-rule species
    keep_regex: str = ""
    # selective (two-zone) reduction: the keep rule defines the CANDIDATE core (fuel
    # sub-mechanism); the core is reduced on its own, with its own threshold, and then
    # the base chemistry is reduced around the retained core.
    sel_enabled: bool = False
    sel_sources: list[str] = field(default_factory=list)  # graph sources of the core (fuel)
    sel_eps: float | None = None      # core threshold; None = bisection ("auto")
    sel_max_evaluations: int = 8
    sel_error_share: float = 0.5      # fraction of each tolerance the core stage may use
    sel_protect_reactions: bool = True  # reaction pruning never removes core reactions
    sel_core_as_sources: bool = False   # base graph search also starts from the kept core
    # flame database (Zero-RK flames): flame targets solved with ZRK run in a FLAME_DATABASE
    # block that loads a private copy of this database as initial guesses
    flame_db: str | None = None
    flame_db_dir: str = "ZRKFlameDatabases"
    flame_db_sweep: dict = field(default_factory=lambda: {
        "TEMPERATURE_SWEEP_STEPS": 10, "PRESSURE_SWEEP_STEPS": 10, "PHI_SWEEP_STEPS": 5,
        "NPROCS_UNSTEADY": 1, "NPROCS_STEADY": 1, "MIN_PTS_PER_LF": 12})
    method: str = "DRGEP"
    # error evaluation
    error_metric: str = "relative"   # relative | log | errf
    error_floor: float = 0.0          # species values below floor x (max of that species over
                                      # the dataset's points, detailed mech) are compared on an
                                      # absolute scale: trace concentrations (unreacted JSR
                                      # points) cannot dominate the error
    # threshold search
    eps_start: float | None = None   # optional first threshold to try
    max_evaluations: int = 14
    # state sampling
    sample_dT: float = 15.0
    sample_log_t: int = 25
    sample_max: int = 80
    # sensitivity analysis stage
    sa_enabled: bool = False
    sa_factor: float = 10.0          # candidates: score in [eps, eps*sa_factor]
    sa_max_candidates: int = 30
    sa_scope: str = "borderline"     # borderline: score < eps*sa_factor | all: every removable
                                     # retained species (lowest scores first, max_candidates)
    sa_batch: bool = True            # accumulate in batches with bisection (few runs) instead
                                     # of one Optima++ run per species
    sa_max_evaluations: int = 200    # cap on Optima++ runs of the whole stage
    # reaction pruning stage
    rxn_enabled: bool = False
    rxn_max_evaluations: int = 10
    # isomer lumping stage (after reaction pruning): isomers outside the protected set and
    # outside the core are merged into their most abundant member
    lump_enabled: bool = False
    lump_max_evaluations: int = 8
    lump_thermo_tol: float = 3.0     # max |G_i - G_rep|/RT (600-1500 K) for lumpable isomers
    lump_share_tol: float = 0.7      # max |ln(share in a dataset / mean share)| (0.7 = factor 2)
    lump_min_carbon: int = 2         # only isomers with at least this many C atoms
    lump_include_core: bool = False  # selective mode: also lump core (fuel) species
    # shared checkpoints: reference run, graph scores and candidate evaluations are reused by
    # any job with the same mechanism + targets (rapod/_checkpoints)
    checkpoints: bool = True
    # misc
    workdir: str = "rapod"
    keep_optima_outputs: bool = True
    timeout: float | None = None     # seconds per Optima++ run (None = automatic)
    timeout_factor: float = 5.0      # automatic limit: factor x reference run time (min. 120 s)
    job_time_limit: float | None = None  # Optima++ TIME_LIMIT: seconds per single simulation;
                                     # a job over it is killed and marked FAILED (reference:
                                     # point ignored; candidate: counts as failed)

    @property
    def solvers(self) -> list[str]:
        """Solvers used by the targets, in order of first use."""
        out = []
        for t in self.targets:
            if t.solver not in out:
                out.append(t.solver)
        return out or [self.solver]

    @property
    def mech_name(self) -> str:
        return Path(self.mech_file).stem


def parse_xml(path: str):
    """ElementTree root of an RKD file. Tolerates stray '&' (e.g. in author lists), which
    Optima++ accepts but strict XML parsers reject. The file itself is not changed."""
    import xml.etree.ElementTree as ET
    try:
        return ET.parse(path).getroot()
    except ET.ParseError:
        txt = Path(path).read_text(errors="replace")
        txt = re.sub(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)", "&amp;", txt)
        return ET.fromstring(txt.encode("utf-8") if txt.lstrip().startswith("<?xml") else txt)


def count_points(xml: str) -> int:
    """Number of experimental datapoints of an RKD file (first non-profile dataGroup;
    volume/pressure histories of RCM and shock-tube files are not counted)."""
    try:
        root = parse_xml(xml)
    except Exception:
        return 0
    groups = root.findall("dataGroup")
    for g in groups:
        names = {p.get("name") for p in g.findall("property")}
        if not names or names <= {"time", "volume", "pressure", "temperature"} and "time" in names:
            continue
        return len(g.findall("dataPoint"))
    return len(groups[0].findall("dataPoint")) if groups else 0


def _parse_points(text, n_max: int | None = None) -> list[int]:
    pts: list[int] = []
    if str(text).strip().lower() in ("all", "*", ""):
        return list(range(1, (n_max or 0) + 1))
    for tok in re.split(r"[,\s]+", str(text).strip()):
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            pts.extend(range(int(a), int(b) + 1))
        else:
            pts.append(int(float(tok)))
    return pts


def _float(x) -> float:
    """Float conversion that also accepts decimal commas (0,01)."""
    return float(str(x).strip().replace(",", "."))


def _species_list(x) -> list[str]:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return []
    if isinstance(x, (list, tuple)):
        return [str(s).strip() for s in x if str(s).strip()]
    return [s.strip() for s in re.split(r"[,\s]+", str(x)) if s.strip()]


def _xml_path(name: str) -> str:
    p = str(name).strip()
    if not p.lower().endswith(".xml"):
        p += ".xml"
    if os.sep not in p and "/" not in p:
        p = os.path.join("xml", p)
    return p


def load_config(path: str) -> Config:
    if path.lower().endswith(".csv"):
        return _load_legacy_csv(path)
    if yaml is None:
        sys.exit("PyYAML is required for YAML configs (pip install pyyaml).")
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)

    mech = d.get("mech_file") or os.path.join("mechanisms", f"{d['mechanism']}.inp")
    cfg = Config(name=d.get("name", Path(path).stem), mech_file=mech)
    simple = ["tran_file", "solver", "threads", "optima", "settings_tag", "sigma_file",
              "backend", "optima_root",
              "method", "eps_start", "max_evaluations", "workdir", "timeout",
              "keep_optima_outputs"]
    if "timeout_factor" in d and d["timeout_factor"]:
        cfg.timeout_factor = float(d["timeout_factor"])
    if d.get("job_time_limit"):
        cfg.job_time_limit = float(d["job_time_limit"])
    for k in simple:
        if k in d and d[k] is not None:
            setattr(cfg, k, d[k])
    cfg.extra_mechtest_lines = list(d.get("extra_mechtest_lines", []) or [])
    cfg.target_species = _species_list(d.get("target_species"))
    cfg.keep_species = _species_list(d.get("keep_species"))
    kr = d.get("keep_rule", {}) or {}
    cfg.keep_min_C = int(kr.get("min_carbon", 0) or 0)
    cfg.keep_min_O = int(kr.get("min_oxygen", 0) or 0)
    cfg.keep_max_C = int(kr.get("max_carbon", 0) or 0)
    cfg.keep_as_sources = bool(kr.get("follow_dependencies", False))
    cfg.keep_regex = str(kr.get("regex", "") or "")
    fdb = d.get("flame_database", {}) or {}
    if isinstance(fdb, str):
        fdb = {"name": fdb}
    cfg.flame_db = (str(fdb.get("name")).strip() or None) if fdb.get("name") else None
    cfg.flame_db_dir = str(fdb.get("folder", cfg.flame_db_dir))
    for k, v in (fdb.get("zrk_settings") or {}).items():
        cfg.flame_db_sweep[str(k).upper()] = v
    sel = d.get("selective", {}) or {}
    cfg.sel_enabled = bool(sel.get("enabled", False))
    cfg.sel_sources = _species_list(sel.get("core_sources"))
    ce = sel.get("core_eps", "auto")
    cfg.sel_eps = None if ce in (None, "", "auto") else _float(ce)
    cfg.sel_max_evaluations = int(sel.get("max_evaluations", cfg.sel_max_evaluations))
    cfg.sel_error_share = _float(sel.get("error_share", cfg.sel_error_share))
    cfg.sel_protect_reactions = bool(sel.get("protect_core_reactions", True))
    cfg.sel_core_as_sources = bool(sel.get("core_as_sources", False))
    err = d.get("error", {}) or {}
    cfg.error_metric = err.get("metric", cfg.error_metric)
    cfg.error_floor = float(err.get("floor", cfg.error_floor))
    smp = d.get("sampling", {}) or {}
    cfg.sample_dT = float(smp.get("dT", cfg.sample_dT))
    cfg.sample_log_t = int(smp.get("log_time_points", cfg.sample_log_t))
    cfg.sample_max = int(smp.get("max_points", cfg.sample_max))
    sa = d.get("sensitivity_stage", {}) or {}
    cfg.sa_enabled = bool(sa.get("enabled", False))
    cfg.sa_factor = float(sa.get("score_factor", cfg.sa_factor))
    cfg.sa_max_candidates = int(sa.get("max_candidates", cfg.sa_max_candidates))
    cfg.sa_scope = str(sa.get("scope", cfg.sa_scope))
    cfg.sa_batch = bool(sa.get("batch", cfg.sa_batch))
    cfg.sa_max_evaluations = int(sa.get("max_evaluations", cfg.sa_max_evaluations))
    lp = d.get("lumping", {}) or {}
    cfg.lump_enabled = bool(lp.get("enabled", False))
    cfg.lump_max_evaluations = int(lp.get("max_evaluations", cfg.lump_max_evaluations))
    cfg.lump_thermo_tol = float(lp.get("thermo_tolerance", cfg.lump_thermo_tol))
    cfg.lump_share_tol = float(lp.get("share_tolerance", cfg.lump_share_tol))
    cfg.lump_min_carbon = int(lp.get("min_carbon", cfg.lump_min_carbon))
    cfg.lump_include_core = bool(lp.get("include_core", cfg.lump_include_core))
    if "checkpoints" in d:
        cfg.checkpoints = bool(d["checkpoints"])
    rx = d.get("reaction_pruning", {}) or {}
    cfg.rxn_enabled = bool(rx.get("enabled", False))
    cfg.rxn_max_evaluations = int(rx.get("max_evaluations", cfg.rxn_max_evaluations))
    default_tol = _float(d.get("tolerance", 0.05))
    for t in d.get("targets", []):
        xp = _xml_path(t["xml"])
        cfg.targets.append(Target(
            xml=xp,
            points=_parse_points(t.get("points", "all"), count_points(xp)),
            tolerance=_float(t.get("tolerance", default_tol)),
            species=_species_list(t.get("species")),
            metric=(str(t["metric"]).strip().lower() if t.get("metric") else None),
            solver=(str(t["solver"]).strip() if t.get("solver") else None),
        ))
    return _validate(cfg)


def _load_legacy_csv(path: str) -> Config:
    """Read the RAPOD3 jobs.csv (NAME;MECHANISM;SOLVER;THREADS;MMAX;SIGMAFILE;XML;POINTS;ISPEC;SSTART;ETOL)."""
    df = pd.read_csv(path, sep=";", dtype=str).fillna("")
    first = df.iloc[0]
    cfg = Config(name=first["NAME"].strip(),
                 mech_file=os.path.join("mechanisms", f"{first['MECHANISM'].strip()}.inp"))
    cfg.solver = first["SOLVER"].strip() or cfg.solver
    if first.get("THREADS", "").strip():
        cfg.threads = int(_float(first["THREADS"]))
    if first.get("MMAX", "").strip():
        cfg.max_evaluations = int(_float(first["MMAX"]))
    sf = first.get("SIGMAFILE", "").strip()
    cfg.sigma_file = None if sf.upper() in ("", "NO") else sf
    if "METHOD" in df.columns and first["METHOD"].strip():
        cfg.method = first["METHOD"].strip()
    last_tol = 0.05
    for _, row in df.iterrows():
        if not row["XML"].strip():
            continue
        tol = _float(row["ETOL"]) if row.get("ETOL", "").strip() else last_tol
        last_tol = tol
        spc = _species_list(row.get("ISPEC", ""))
        cfg.target_species.extend(s for s in spc if s not in cfg.target_species)
        xp = _xml_path(row["XML"])
        row_solver = row.get("SOLVER", "").strip() or None
        cfg.targets.append(Target(xml=xp, solver=row_solver,
                                  points=_parse_points(row["POINTS"], count_points(xp)),
                                  tolerance=tol))
    # SSTART was the initial DRG threshold in RAPOD3 (given as e.g. 5 -> 5 %)
    ss = first.get("SSTART", "").strip()
    if ss:
        v = _float(ss)
        cfg.eps_start = v / 100.0 if v >= 1.0 else v
    return _validate(cfg)


def mech_species_list(path: str) -> list[str]:
    """Species names from the SPECIES block of a Chemkin file."""
    out, inside = [], False
    for line in Path(path).read_text(errors="replace").splitlines():
        s = line.split("!")[0].strip()
        if not s:
            continue
        u = s.upper()
        if not inside and re.match(r"^SPEC(IES)?\b", u):
            inside = True
            s = re.sub(r"^\S+", "", s).strip()
            u = s.upper()
        if inside:
            if u.startswith("END") or re.match(r"^(THERMO|REAC)", u):
                break
            toks = s.split()
            if toks and toks[-1].upper() == "END":
                out += toks[:-1]
                break
            out += toks
    return out


def transport_species(path: str) -> set[str]:
    names = set()
    for line in Path(path).read_text(errors="replace").splitlines():
        p = line.split("!")[0].split()
        if len(p) >= 7 and p[1] in ("0", "1", "2"):
            names.add(p[0].upper())
    return names


def is_flame(xml: str) -> bool:
    try:
        head = Path(xml).read_text(errors="replace")[:6000].lower()
    except OSError:
        return False
    return "burning velocity" in head or "<kind>flame</kind>" in head


def missing_transport(cfg) -> list[str]:
    """Species of the mechanism without transport data (only matters for flames)."""
    if not cfg.tran_file or not os.path.exists(cfg.tran_file):
        return []
    have = transport_species(cfg.tran_file)
    return [s for s in mech_species_list(cfg.mech_file) if s.upper() not in have]


SOLVERS = ("OS", "cantera", "ZRK", "FM")


def norm_solver(s: str | None) -> str | None:
    if s is None or str(s).strip() in ("", "default"):
        return None
    u = str(s).strip().upper()
    u = {"CANTERA": "cantera", "CNT": "cantera", "OPENSMOKE": "OS", "ZERO-RK": "ZRK",
         "ZERORK": "ZRK", "FLAMEMASTER": "FM"}.get(u, u)
    if u not in SOLVERS:
        sys.exit(f"Unknown solver '{s}'. Choose one of {SOLVERS}.")
    return u


def experiment_kind(xml: str) -> str:
    """flame | rcm | jsr | 0d (for solver-specific checks)."""
    try:
        head = Path(xml).read_text(errors="replace")[:6000].lower()
    except OSError:
        return "0d"
    if "burning velocity" in head or "<kind>flame</kind>" in head:
        return "flame"
    if "rapid compression" in head:
        return "rcm"
    if "stirred reactor" in head or "jet stirred" in head:
        return "jsr"
    return "0d"


ZRK_EXECUTABLES = {
    "flame": ["premixed_steady_flame_solver.x", "premixed_unsteady_flame_solver.x"],
    "rcm": ["variable_volume.x"],
    "jsr": ["constVolumePSR.x"],
    "0d": ["constVolumeWSR.x"],
}


def zrk_missing(cfg) -> list[str]:
    """Zero-RK executables expected in executables/zero-rk/ but not found (warning only:
    Optima++ may be configured to find them elsewhere)."""
    root = Path(cfg.optima).resolve().parents[2]
    d = root / "executables" / "zero-rk"
    miss = []
    for t in cfg.targets:
        if t.solver != "ZRK":
            continue
        need = ZRK_EXECUTABLES[experiment_kind(t.xml)]
        if not any((d / n).exists() for n in need):
            m = " or ".join(need)
            if m not in miss:
                miss.append(m)
    return miss


def resolve_optima(path: str) -> str:
    """Optima++ executable: as given, with .exe on Windows, or the usual install locations."""
    cands = [path]
    if os.name == "nt":
        cands += [path + ".exe", "OptimaPP.exe", os.path.join("bin", "Release", "OptimaPP.exe"),
                  os.path.join("bin", "OptimaPP.exe")]
    for c in cands:
        if os.path.isfile(c):
            return c
    return path


BACKENDS = ("auto", "optima", "cantera")


def resolve_backend(cfg: Config) -> str:
    """'optima' or 'cantera' (standalone). auto: Optima++ if its executable is found."""
    b = str(cfg.backend or "auto").strip().lower()
    b = {"optimapp": "optima", "optima++": "optima", "standalone": "cantera",
         "ct": "cantera"}.get(b, b)
    if b not in BACKENDS:
        sys.exit(f"Unknown backend '{cfg.backend}'. Choose one of {BACKENDS}.")
    if b == "auto":
        b = "optima" if os.path.isfile(cfg.optima) else "cantera"
    return b


def _validate(cfg: Config) -> Config:
    cfg.optima = resolve_optima(cfg.optima)
    if os.environ.get("RAPOD_BACKEND"):         # --backend on the command line
        cfg.backend = os.environ["RAPOD_BACKEND"]
    cfg.backend = resolve_backend(cfg)
    if cfg.backend == "optima" and not os.path.isfile(cfg.optima):
        print(f"[warning] Optima++ executable not found: {cfg.optima} (set 'optima:' in the config, "
              "give the installation with --root, or use backend: cantera)")
    cfg.method = cfg.method.upper()
    if cfg.method not in METHODS:
        sys.exit(f"Unknown method '{cfg.method}'. Choose one of {METHODS}.")
    if cfg.error_metric not in ("relative", "log", "errf"):
        sys.exit("error.metric must be 'relative', 'log' or 'errf'.")
    for t in cfg.targets:
        if t.metric not in (None, "relative", "log", "errf"):
            sys.exit(f"{t.xml}: metric must be 'relative', 'log' or 'errf'.")
        t.metric = t.metric or cfg.error_metric
    cfg.solver = norm_solver(cfg.solver) or "OS"
    for t in cfg.targets:
        t.solver = norm_solver(t.solver) or cfg.solver
    if not cfg.targets:
        sys.exit("No targets (XML files / points) were given.")
    if not cfg.target_species:
        sys.exit("No target species were given (target_species / ISPEC).")
    for t in cfg.targets:
        if not os.path.exists(t.xml):
            sys.exit(f"XML file not found: {t.xml}")
        n = count_points(t.xml)
        bad = [p for p in t.points if p < 1 or (n and p > n)]
        if bad:
            sys.exit(f"{t.xml} has {n} datapoints; invalid point numbers: {bad}")
        if not t.points:
            sys.exit(f"No points selected for {t.xml}")
    if not os.path.exists(cfg.mech_file):
        sys.exit(f"Mechanism file not found: {cfg.mech_file}")
    if cfg.sel_enabled:
        if not (cfg.keep_min_C > 0 or cfg.keep_regex):
            sys.exit("selective.enabled needs a keep_rule (min_carbon and/or regex) that "
                     "describes the candidate core (e.g. the fuel sub-mechanism).")
        if not 0 < cfg.sel_error_share <= 1:
            sys.exit("selective.error_share must be in (0, 1].")
        if cfg.sel_eps is not None and cfg.sel_eps < 0:
            sys.exit("selective.core_eps must be >= 0 or 'auto'.")
    if cfg.backend == "cantera":
        return _validate_standalone(cfg)
    if cfg.flame_db:
        fl = [t for t in cfg.targets if is_flame(t.xml)]
        if not any(t.solver == "ZRK" for t in fl):
            print("[warning] flame_database is set, but no flame target uses the ZRK solver; "
                  "it is only used for Zero-RK flames.")
        if not (Path(cfg.flame_db_dir) / cfg.flame_db / "solutions").exists():
            sys.exit(f"Flame database not found: {Path(cfg.flame_db_dir) / cfg.flame_db}. Build it "
                     "first (python3 flame_grid.py ... then run the generated flamedb_<name>.opp).")
        for t in fl:
            if t.solver == "ZRK" and t.metric == "errf":
                sys.exit(f"{t.xml}: the errf metric is not available for flame-database targets; "
                         "use relative or log.")
    elif any(is_flame(t.xml) and t.solver == "ZRK" for t in cfg.targets):
        print("[warning] Zero-RK flame targets without a flame_database: cold starts of the "
              "Zero-RK flame solver often fail or hang. See flame_grid.py.")
    miss_zrk = zrk_missing(cfg)
    if miss_zrk:
        print("[warning] Zero-RK is selected but these executables are not in "
              "executables/zero-rk/: " + "; ".join(miss_zrk)
              + " (see executables/zero-rk/README.md)")
    flames = [t.xml for t in cfg.targets if is_flame(t.xml)]
    if flames:
        if not cfg.tran_file:
            sys.exit(f"Flame targets ({', '.join(flames)}) need a transport file (tran_file).")
        if not os.path.exists(cfg.tran_file):
            sys.exit(f"Transport file not found: {cfg.tran_file}")
        miss = missing_transport(cfg)
        if miss:
            sys.exit(f"{len(miss)} species have no transport data in {cfg.tran_file}; the flame "
                     f"solver would stop. Missing: {' '.join(miss)}")
    return cfg


def _validate_standalone(cfg: Config) -> Config:
    """Checks of the standalone (Cantera) backend."""
    if any(t.metric == "errf" for t in cfg.targets):
        sys.exit("The errf metric needs Optima++ (experimental uncertainties); use relative or "
                 "log with the standalone backend.")
    other = sorted({t.solver for t in cfg.targets} - {"cantera"})
    if other:
        print(f"[note] standalone backend: every target is simulated with Cantera "
              f"(solver setting {', '.join(other)} ignored)")
    for t in cfg.targets:
        t.solver = "cantera"
    cfg.solver = "cantera"
    flames = [t.xml for t in cfg.targets if is_flame(t.xml)]
    if flames and Path(cfg.mech_file).suffix.lower() not in (".yaml", ".yml"):
        side = Path(cfg.mech_file).with_suffix(".yaml")
        if not cfg.tran_file and not side.exists():
            sys.exit(f"Flame targets ({', '.join(flames)}) need a transport file (tran_file).")
        if cfg.tran_file and not os.path.exists(cfg.tran_file):
            sys.exit(f"Transport file not found: {cfg.tran_file}")
        miss = missing_transport(cfg)
        if miss:
            sys.exit(f"{len(miss)} species have no transport data in {cfg.tran_file}. "
                     f"Missing: {' '.join(miss)}")
    return cfg


def make_runner(cfg: Config, resume: bool = False):
    """Simulation backend of a job: OptimaRunner or the standalone CanteraRunner."""
    if cfg.backend == "cantera":
        import rapod_standalone as rs
        return rs.CanteraRunner(cfg, resume, parse_xml=parse_xml, fallback=cantera_fallback,
                                reaction_key=reaction_key, canonical_group=canonical_group,
                                is_flame=is_flame)
    return OptimaRunner(cfg, resume)


# =============================================================================
# Optima++ interface
# =============================================================================
class OptimaRunner:
    """Writes Optima++ input files, runs them and parses the results."""

    backend = "optima"

    def __init__(self, cfg: Config, resume: bool = False):
        self.cfg = cfg
        self.resume = resume
        self.auto_timeout = None          # set after the reference run
        self.last_runtime = 0.0
        self.root = Path(cfg.workdir) / cfg.name
        (self.root / "inputs").mkdir(parents=True, exist_ok=True)
        (self.root / "mechs").mkdir(parents=True, exist_ok=True)
        (self.root / "compiled").mkdir(parents=True, exist_ok=True)
        if not os.path.exists(cfg.optima):
            sys.exit(f"Optima++ executable not found at '{cfg.optima}'. "
                     "Run RAPOD4 from the Optima++ root folder or set 'optima'.")

    # ---------------------------------------------------------------- inputs
    def _compile_lines(self, tag: str, need_yaml: bool) -> list[str]:
        out = []
        comp = self.root / "compiled"
        sol = self.cfg.solvers
        if "OS" in sol:
            out.append(f"COMPILE_OS {comp / (tag + '_OS')}")
        if "ZRK" in sol:
            out.append(f"COMPILE_ZRK {comp / (tag + '_ZRK')}")
        if "FM" in sol:
            out.append(f"COMPILE_FM {comp / (tag + '.FM')}")
        if "cantera" in sol or need_yaml:
            out.append(f"COMPILE_CNT {comp / (tag + '.yaml')}")
        return out

    def _target_kind(self, t) -> str:
        """'flamedb' for Zero-RK flame targets when a flame database is used, else 'mechtest'."""
        return "flamedb" if (self.cfg.flame_db and t.solver == "ZRK" and is_flame(t.xml)) \
            else "mechtest"

    def blocks(self) -> list[tuple[str, str, str]]:
        """(solver, output subfolder, kind) of the Optima++ blocks of one run. With a single
        MECHTEST block no ID is used, so the outputs stay where they always were."""
        out = []
        for t in self.cfg.targets:
            k = self._target_kind(t)
            key = (t.solver, k)
            if key not in [(b[0], b[2]) for b in out]:
                out.append((t.solver, "", k))
        if not out:
            out = [(self.cfg.solver, "", "mechtest")]
        if len(out) == 1 and out[0][2] == "mechtest":
            return out
        return [(s, s + ("flame" if k == "flamedb" else ""), k) for s, _, k in out]

    def groups(self) -> list[tuple[str, str]]:
        """(solver, output subfolder) of every block (see blocks())."""
        return [(s, sub) for s, sub, _ in self.blocks()]

    # ------------------------------------------------------- flame database
    @property
    def flame_db_work(self) -> str | None:
        """Private copy of the flame database for this job (candidates add solutions to it)."""
        return f"{self.cfg.flame_db}__rapod_{self.cfg.name}" if self.cfg.flame_db else None

    def prepare_flame_db(self):
        if not self.cfg.flame_db:
            return
        src = Path(self.cfg.flame_db_dir) / self.cfg.flame_db
        dst = Path(self.cfg.flame_db_dir) / self.flame_db_work
        if dst.exists() and self.resume:
            print(f"  Flame database: reusing the job copy {dst}")
            return
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        n = len(self._db_entries())
        print(f"  Flame database: {n} stored flames, working on the copy {dst} "
              f"(the master database is not modified)")

    def _db_entries(self) -> dict:
        """{id: experiment} of the job's database copy."""
        f = Path(self.cfg.flame_db_dir) / (self.flame_db_work or "") / "solutions"
        out = {}
        if self.cfg.flame_db and f.exists():
            for line in f.read_text().splitlines():
                p = line.split()
                if len(p) >= 2:
                    out[p[0]] = p[1]
        return out

    def yaml_path(self, tag: str) -> Path:
        return self.root / "compiled" / f"{tag}.yaml"

    def mech_path(self, tag: str) -> Path:
        return self.root / "mechs" / f"{tag}.inp"

    def write_input(self, tag: str, remove_species=(), remove_reactions=(),
                    save_states=False, need_yaml=False, results_to_xml=False,
                    targets_from_ref: str | None = None, mech_file: str | None = None) -> Path:
        c = self.cfg
        L = ["", "MECHMOD", f"USE_NAME {tag}", f"MECH_FILE {mech_file or c.mech_file}"]
        if c.tran_file:
            L.append(f"TRAN_FILE {c.tran_file}")
        if remove_species:
            L.append("REMOVE_SPECIES " + " ".join(remove_species))
        if remove_reactions:
            # one keyword line per chunk keeps the lines readable
            chunk = 40
            rr = list(remove_reactions)
            for i in range(0, len(rr), chunk):
                L.append("REMOVE_REACTION " + " ".join(rr[i:i + chunk]))
        L.append(f"PRINT_CKII_MECH {self.mech_path(tag)}")
        L += self._compile_lines(tag, need_yaml)
        L += ["END"]
        for solver, sub, kind in self.blocks():
            if kind == "flamedb":
                L += ["", "FLAME_DATABASE", f"MECHANISM {tag}", f"SOLVER {solver}", f"ID {sub}",
                      "ZRK_SETTINGS"]
                L += [f"  {k} {v}" for k, v in c.flame_db_sweep.items()]
                L += ["END", f"THREAD_LIMIT {int(c.threads)}", "OVERWRITE_RESULTS",
                      "FORCE_RECALCULATE", f"LOAD_DATABASE {self.flame_db_work}"]
                if c.settings_tag:
                    L.append(f"SETTINGS_TAG {c.settings_tag}")
                for t in c.targets:
                    if t.solver == solver and self._target_kind(t) == "flamedb":
                        L.append(f"NAME {t.xml} POINTS {' '.join(str(p) for p in t.points)}")
                L += ["END"]
                continue
            L += ["", "MECHTEST", f"MECHANISM {tag}", f"SOLVER {solver}"]
            if sub:
                L.append(f"ID {sub}")
            L += [f"THREAD_LIMIT {int(c.threads)}", "OVERWRITE_RESULTS", "PLOTS false"]
            if c.job_time_limit:
                L.append(f"TIME_LIMIT {int(c.job_time_limit)}")
            if c.settings_tag:
                L.append(f"SETTINGS_TAG {c.settings_tag}")
            if save_states:
                L.append("SAVE_STATES CSV")
            if results_to_xml:
                L.append("RESULTS_TO_XML")
            if c.sigma_file and any(t.metric == "errf" for t in c.targets):
                L.append(f"SIGMA_FILE {c.sigma_file}")
            L += list(c.extra_mechtest_lines)
            for t in c.targets:
                if t.solver != solver or self._target_kind(t) != "mechtest":
                    continue
                pts = " ".join(str(p) for p in t.points)
                if targets_from_ref:
                    xml = Path("outputs") / targets_from_ref / sub / "xmls" / f"{t.xml_id}_results.xml"
                else:
                    xml = t.xml
                L.append(f"NAME {xml} POINTS {pts}")
            L += ["END"]
        L += [""]
        path = self.root / "inputs" / f"{tag}.opp"
        path.write_text("\n".join(L))
        return path

    # ------------------------------------------------------------------ run
    def out_dir(self, inp: Path) -> Path:
        return Path("outputs") / inp.name

    def run(self, inp: Path, label: str = "") -> Path:
        out = self.out_dir(inp)
        tag = inp.stem
        done = [out / sub / f"mechTestResults_{tag}.csv" for _, sub in self.groups()]
        if self.resume and all(f.exists() for f in done):
            # the stored run must cover the current targets (points may have been changed)
            have = {(k[0], k[1]) for k in self.read_results(out, tag)}
            need = {(t.xml_id, p) for t in self.cfg.targets for p in t.points}
            if need <= have:
                print(f"    [resume] using existing results of {inp.name}")
                return out
            print(f"    [resume] stored results of {inp.name} do not cover the current "
                  f"targets - running again")
        if out.exists():
            shutil.rmtree(out, ignore_errors=True)
        db_before = set(self._db_entries())
        t0 = time.time()
        log = self.root / "inputs" / f"{tag}.log"
        limit = self.cfg.timeout or self.auto_timeout
        with open(log, "w") as fl:
            # own process group, so a hung solver (e.g. a flame that does not converge with an
            # over-reduced mechanism) can be killed together with Optima++
            proc = subprocess.Popen([self.cfg.optima, str(inp)], stdout=fl,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = proc.wait(timeout=limit)
            except subprocess.TimeoutExpired:
                self._kill(proc)
                rc = -999
        self.last_runtime = time.time() - t0
        dt = self.last_runtime
        if self.cfg.flame_db:
            new = {i: e for i, e in self._db_entries().items() if i not in db_before}
            (out / "flame_solutions.json").parent.mkdir(parents=True, exist_ok=True)
            (out / "flame_solutions.json").write_text(json.dumps(new, indent=1))
        if rc == -999:
            print(f"    Optima++ {label or inp.name}: stopped after {dt:.0f} s (time limit) "
                  "-> counted as failed")
            for f in done:
                if f.exists():
                    f.unlink()
            return out
        if rc != 0 or not all(f.exists() for f in done):
            tail = "".join(open(log, errors="replace").readlines()[-25:])
            print(f"\n[ERROR] Optima++ run '{inp.name}' failed (exit code {rc}). Log: {log}\n{tail}")
        else:
            print(f"    Optima++ {label or inp.name}: {dt:.0f} s")
        return out

    @staticmethod
    def _kill(proc):
        import signal
        if os.name == "nt":                       # Windows: kill Optima++ and its solver children
            subprocess.call(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass

    # -------------------------------------------------------------- results
    def read_results(self, out: Path, tag: str) -> dict:
        """{(xml_id, point, species): simulated value} over all solver groups."""
        res = {}
        for _, sub in self.groups():
            res.update(self._read_results(out / sub, tag))
        return res

    def read_errf(self, out: Path) -> dict:
        vals = {}
        for _, sub in self.groups():
            vals.update(self._read_errf(out / sub))
        return vals

    def state_files(self, out: Path) -> dict:
        files = {}
        for _, sub in self.groups():
            files.update(self._state_files(out / sub))
        files.update(self._flame_db_states(out))
        return files

    def _flame_db_states(self, out: Path) -> dict:
        """Flame profiles of a run, taken from the solutions it added to the flame database
        (SAVE_STATES does not work in FLAME_DATABASE blocks) and written as states CSVs."""
        f = out / "flame_solutions.json"
        if not self.cfg.flame_db or not f.exists():
            return {}
        db = Path(self.cfg.flame_db_dir) / self.flame_db_work
        files = {}
        mw = None
        for sid, exp in json.loads(f.read_text()).items():
            m = re.match(r"(.+)_p(\d+)$", exp)
            if not m:
                continue
            key = (m.group(1), int(m.group(2)))
            ymlf = db / "solutionFiles" / f"sol_{sid}.yaml"
            if not ymlf.exists():
                continue
            meta = yaml.safe_load(ymlf.read_text()) if yaml else {}
            csv = out / "flame_states" / f"states_{key[0]}_p{key[1]}.csv"
            if not csv.exists():
                if mw is None:
                    mw = molecular_weights(self.cfg.mech_file)
                try:
                    zrk_solution_to_csv(db / "solutionFiles" / meta["data_file"],
                                        db / "solutionFiles" / meta["grid_file"],
                                        float(meta["pressure"]), mw, csv)
                except Exception as e:
                    print(f"    [warning] could not read flame solution {sid} ({exp}): {e}")
                    continue
            files[key] = csv
        return files

    def runtime_estimate(self, out: Path) -> float:
        """Wall-time estimate of a finished run from Optima++'s runtimes.txt files
        (the MECHTEST blocks run one after the other)."""
        total = 0.0
        for _, sub in self.groups():
            rt = out / sub / "runtimes.txt"
            vals = []
            if rt.exists():
                for l in rt.read_text().splitlines():
                    p_ = l.split()
                    if len(p_) == 2 and "_" in p_[0]:
                        try:
                            vals.append(float(p_[1]))
                        except ValueError:
                            pass
            if vals:
                total += max(max(vals), sum(vals) / max(1, self.cfg.threads))
        return total + 10 if total else 0.0

    @staticmethod
    def _read_results(out: Path, tag: str) -> dict:
        """{(xml_id, point, species): simulated value (nan if failed)}"""
        f = out / f"mechTestResults_{tag}.csv"
        res = {}
        if not f.exists():
            return res
        for line in f.read_text().splitlines():
            parts = [p.strip() for p in line.split(";")]
            if len(parts) < 5 or not parts[0]:
                continue
            xml_id = Path(parts[0]).stem
            if xml_id.endswith("_results"):      # errf runs use the reference results xmls
                xml_id = xml_id[: -len("_results")]
            try:
                val = float(parts[4])
            except ValueError:
                val = float("nan")  # FAILED
            if any(p.startswith("WARN_NO_IGN") for p in parts[5:]):
                val = float("nan")  # no ignition within the simulated time: not a usable IDT
            res[(xml_id, int(parts[1]), parts[2])] = val
        return res

    @staticmethod
    def _read_errf(out: Path) -> dict:
        """Per-dataset E values from the 'errfValues' table (unweighted column)."""
        f = out / "errfValues"
        vals = {}
        if not f.exists():
            return vals
        lines = f.read_text().splitlines()
        start = None
        for i, l in enumerate(lines):
            if l.strip().startswith("Dataset") and "Incl. series" in l:
                start = i + 1
        if start is None:
            return vals
        for l in lines[start:]:
            p = l.split()
            if len(p) >= 6:
                try:
                    v = float(p[5])
                except ValueError:
                    v = float("inf")
                vals[Path(p[0]).stem.replace("_results", "")] = v if math.isfinite(v) else float("inf")
        return vals

    @staticmethod
    def _state_files(out: Path) -> dict:
        """{(xml_id, point): csv path} built from the *.info.txt files in debug/."""
        files = {}
        dbg = out / "debug"
        if not dbg.is_dir():
            return files
        for info in dbg.glob("states_*.info.txt"):
            meta = {}
            for line in info.read_text().splitlines():
                m = re.match(r"(\S.*?)\s{2,}(.*)$", line)
                if m:
                    meta[m.group(1).strip()] = m.group(2).strip()
            csv = Path(str(info).replace(".info.txt", ".csv"))
            if not csv.exists():
                continue
            xml_id = Path(meta.get("XML path", meta.get("XML", "?"))).stem
            try:
                point = int(meta.get("point", "-1"))
            except ValueError:
                point = -1
            files[(xml_id, point)] = csv
        if not files:  # fallback: parse file names
            for csv in dbg.glob("states_*.csv"):
                m = re.match(r"states_(.+)_p(\d+)_.+\.csv$", csv.name)
                if m:
                    files[(m.group(1), int(m.group(2)))] = csv
        return files


# =============================================================================
# Zero-RK flame solutions (flame database) -> states CSV
# =============================================================================
ATOMIC_WEIGHTS = {"H": 1.00794, "C": 12.0107, "O": 15.9994, "N": 14.0067, "AR": 39.948,
                  "HE": 4.002602, "NE": 20.1797, "KR": 83.798, "XE": 131.293, "S": 32.065,
                  "CL": 35.453, "F": 18.998403, "BR": 79.904, "I": 126.90447, "SI": 28.0855}


def molecular_weights(mech: str) -> dict:
    """{SPECIES: kg/kmol} from the THERMO block of a Chemkin file."""
    mw, inside = {}, False
    for line in Path(mech).read_text(errors="replace").splitlines():
        u = line[:6].upper()
        if u.startswith("THER"):
            inside = True
            continue
        if not inside:
            continue
        if u.startswith("END") or u.startswith("REAC"):
            break
        if len(line) >= 80 and line[79] == "1" and line[:18].split():
            w = 0.0
            for f in [line[24 + 5 * k: 29 + 5 * k] for k in range(4)] + [line[73:78]]:
                e, n = f[:2].strip().upper(), f[2:].strip()
                try:
                    if e and e != "0" and float(n) > 0:
                        w += ATOMIC_WEIGHTS.get(e, 0.0) * float(n)
                except ValueError:
                    pass
            mw[line[:18].split()[0].upper()] = w
    return mw


def zrk_solution_to_csv(data_file: Path, grid_file: Path, pressure: float, mw: dict, csv: Path):
    """Zero-RK flame restart file (binary: n, nvar, time, names[64], values) -> states CSV
    with x[cm], T[K], p[Pa] and mole fractions x_<species>."""
    import struct
    d = data_file.read_bytes()
    n, nv, _ = struct.unpack_from("iid", d)
    off = 16
    names = [d[off + 64 * j: off + 64 * (j + 1)].split(b"\x00")[0].decode().strip() for j in range(nv)]
    off += 64 * nv
    vals = np.frombuffer(d, dtype="<f8", count=nv * n, offset=off).reshape(nv, n)
    grid = np.loadtxt(grid_file)[:n]
    iT = names.index("Temperature")
    sp_idx = [(j, nm[len("MassFraction_"):]) for j, nm in enumerate(names) if nm.startswith("MassFraction_")]
    Y = np.clip(np.array([vals[j] for j, _ in sp_idx]), 0, None)
    W = np.array([mw.get(s.upper(), 0.0) or np.nan for _, s in sp_idx])
    moles = Y / W[:, None]
    moles = np.nan_to_num(moles)
    X = moles / moles.sum(axis=0, keepdims=True)
    df = pd.DataFrame({"x[cm]": grid * 100.0, "T[K]": vals[iT], "p[Pa]": pressure})
    for k, (_, s) in enumerate(sp_idx):
        df["x_" + s] = X[k]
    csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv, index=False)


# =============================================================================
# Cantera copy of the mechanism for the analysis
# =============================================================================
_CK_START = re.compile(r"For\s+Chemkin-PRO/OpenSMOKE\+\+\s+users", re.I)
_CK_END = re.compile(r"Chemkin-PRO/OpenSMOKE\+\+\s+format\s+END", re.I)
_CT_START = re.compile(r"For\s+Cantera/FlameMaster\s+users", re.I)
_CT_END = re.compile(r"Cantera/FlameMaster\s+format\s+END", re.I)


def c3_cantera_swap(lines: list[str]):
    """Comment out 'For Chemkin-PRO/OpenSMOKE++ users' blocks and activate the
    'For Cantera/FlameMaster users' blocks (C3Mech convention)."""
    out, state, n_ck, n_ct = [], None, 0, 0
    for line in lines:
        s = line.strip()
        if s.startswith("!") and _CK_END.search(s):
            state = None
        elif s.startswith("!") and _CK_START.search(s):
            state = None if state == "CK" else "CK"
            n_ck += state == "CK"
        elif s.startswith("!") and _CT_END.search(s):
            state = None
        elif s.startswith("!") and _CT_START.search(s):
            state = "CT"
            n_ct += 1
        elif state == "CK" and s and not s.startswith("!"):
            line = "!CK! " + line
        elif state == "CT" and s.startswith("!"):
            lead = line[: len(line) - len(line.lstrip())]
            body = line.lstrip()
            line = lead + (body[2:] if body.startswith("!!") else body[1:])
        out.append(line)
    return out, n_ck, n_ct


def cantera_fallback(mech_file: str, outdir: Path, tran_file: str | None = None) -> Path:
    """Convert the mechanism with ck2yaml when Optima++ could not.

    Chemkin-Pro collider-specific fall-off keywords (LOWMX/LOWSP, TROEMX/TROESP,
    SRIMX/SRISP) are not supported by Cantera. For the importance analysis only,
    the mixture (MX) parameters are used as ordinary LOW/TROE/SRI and the
    collider-specific (SP) lines are dropped. Optima++ still simulates the exact
    mechanism, so the pass/fail decisions are not affected.
    """
    from cantera import ck2yaml as _ck2yaml
    outdir.mkdir(parents=True, exist_ok=True)
    src = Path(mech_file).read_text(errors="replace").splitlines()
    # 1) C3Mech-style files carry their own Cantera version of these reactions
    src, n_ck, n_ct = c3_cantera_swap(src)
    if n_ct:
        print(f"  Using the mechanism's own 'For Cantera/FlameMaster users' blocks ({n_ct})")
    # 2) anything left: use the mixture (MX) parameters, drop the SP lines
    out, changed = [], 0
    for line in src:
        u = line.lstrip().upper()
        m = re.match(r"(LOW|TROE|SRI|PLOG)(MX|SP)\b", u)
        if m:
            changed += 1
            if m.group(2) == "MX":
                ind = line[: len(line) - len(line.lstrip())]
                out.append(ind + m.group(1) + line.lstrip()[len(m.group(0)):])
            continue                          # SP lines dropped
        out.append(line)
    tmp = outdir / (Path(mech_file).stem + "_cantera_analysis.inp")
    tmp.write_text("\n".join(out) + "\n")
    yml = outdir / (Path(mech_file).stem + "_analysis.yaml")
    print(f"  Converting {Path(mech_file).name} with ck2yaml"
          + (f" ({changed} collider-specific fall-off lines simplified for the analysis)" if changed else ""))
    try:
        _ck2yaml.convert(str(tmp), transport_file=tran_file, out_name=str(yml), quiet=True,
                         permissive=True)
    except TypeError:
        _ck2yaml.convert_mech(str(tmp), transport_file=tran_file, out_name=str(yml), quiet=True,
                              permissive=True)
    except SystemExit:
        sys.exit(f"ck2yaml could not convert {tmp}; see the messages above.")
    return yml


# =============================================================================
# State sampling
# =============================================================================
def coordinate(df: pd.DataFrame) -> tuple[str, bool]:
    """(column, is_time). Transient reactors: t[s]; 1D flames: x[cm] (or another length)."""
    for c in df.columns:
        if c.startswith("t["):
            return c, True
    first = df.columns[0]
    return first, False


def sample_rows(df: pd.DataFrame, dT: float, n_log: int, n_max: int) -> np.ndarray:
    """Pick representative rows of a transient (time) or flame (space) state file."""
    n = len(df)
    if n <= 3:
        return np.arange(n)
    T = df["T[K]"].to_numpy()
    col, is_time = coordinate(df)
    t = df[col].to_numpy(dtype=float)
    idx = {0, n - 1}
    # temperature progress (captures the ignition / heat release region)
    last = T[0]
    for i in range(1, n):
        if abs(T[i] - last) >= dT:
            idx.add(i)
            last = T[i]
    if is_time:
        # logarithmic time grid (captures the induction / low-T chemistry period)
        tp = t[t > 0]
        if n_log > 0 and len(tp) > 1:
            grid = np.geomspace(tp.min(), t.max(), n_log)
            idx.update(np.searchsorted(t, grid).clip(0, n - 1).tolist())
    elif n_log > 0:
        # flame: uniform grid across the reaction zone (where T rises from 1 % to 99 %)
        lo = T.min() + 0.01 * (T.max() - T.min())
        hi = T.min() + 0.99 * (T.max() - T.min())
        zone = np.nonzero((T >= lo) & (T <= hi))[0]
        if len(zone) > 1:
            grid = np.linspace(t[zone[0]], t[zone[-1]], n_log)
            idx.update(np.searchsorted(t, grid).clip(0, n - 1).tolist())
    # maximum heat release region: steepest temperature rise
    with np.errstate(all="ignore"):
        dTdt = np.gradient(T, t, edge_order=1) if np.all(np.diff(t) > 0) else np.diff(T, prepend=T[0])
    dTdt = np.where(np.isfinite(dTdt), np.abs(dTdt), -1.0)   # repeated time stamps, NaN rows
    if np.any(dTdt >= 0):
        imax = int(np.argmax(dTdt))
        idx.update(range(max(0, imax - 2), min(n, imax + 3)))
    idx = np.array(sorted(idx))
    if len(idx) > n_max:
        keep = np.linspace(0, len(idx) - 1, n_max).round().astype(int)
        idx = idx[np.unique(keep)]
    return idx


def load_states(csv: Path, gas: ct.Solution, cfg: Config):
    """Yield (T, p, X) for the sampled rows of one state file."""
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    tcol = next((c for c in df.columns if c.startswith("T[")), None)
    num = df.apply(pd.to_numeric, errors="coerce")
    good = np.isfinite(num.to_numpy(dtype=float)).all(axis=1)
    if tcol is not None:
        good &= (num[tcol] > 0).to_numpy()
    pcol = next((c for c in df.columns if c.startswith("p[")), None)
    if pcol is not None:
        good &= (num[pcol] > 0).to_numpy()
    if not good.all():
        print(f"    [warning] {csv.name}: {int((~good).sum())} of {len(df)} rows are NaN or "
              f"unphysical (failed/diverged simulation) - skipped")
        df = df[good].reset_index(drop=True)
    if df.empty:
        return [], set()
    spcols = [c for c in df.columns if c.startswith("x_")]
    names = [c[2:] for c in spcols]
    missing = [s for s in names if s not in gas.species_names]
    if missing:
        print(f"    [warning] {len(missing)} species in {csv.name} not found in the mechanism "
              f"(e.g. {missing[:5]}) - ignored")
    cols = [(gas.species_index(s), c) for s, c in zip(names, spcols) if s in gas.species_names]
    gidx = np.array([g for g, _ in cols])
    X_all = df[[c for _, c in cols]].to_numpy(dtype=float)
    rows = sample_rows(df, cfg.sample_dT, cfg.sample_log_t, cfg.sample_max)
    initial = set()
    x0 = X_all[0]
    # inlet / initial mixture; flames carry ~1e-15 radical traces at the cold boundary
    for j in np.nonzero(x0 > 1e-6)[0]:
        initial.add(gas.species_names[gidx[j]])
    states = []
    for r in rows:
        X = np.zeros(gas.n_species)
        X[gidx] = np.clip(X_all[r], 0.0, None)
        if X.sum() <= 0:
            continue
        states.append((float(df["T[K]"].iat[r]), float(df["p[Pa]"].iat[r]), X))
    return states, initial


# =============================================================================
# Graph-based importance (DRG, DRGEP, PFA)
# =============================================================================
class GraphAnalyzer:
    def __init__(self, gas: ct.Solution):
        self.gas = gas
        nu_r = np.asarray(gas.reactant_stoich_coeffs, dtype=float)
        nu_p = np.asarray(gas.product_stoich_coeffs, dtype=float)
        self.nu = nu_p - nu_r                                   # S x R
        part = ((nu_r + nu_p) > 0).astype(float)                # delta_Bi
        if sp is not None:
            self.nu_s = sp.csr_matrix(self.nu)
            self.part_T = sp.csr_matrix(part.T)                 # R x S
        else:
            self.nu_s, self.part_T = self.nu, part.T

    def _prod(self, A, B):
        r = A @ B
        return r.toarray() if hasattr(r, "toarray") else np.asarray(r)

    def _scale(self, w):
        """nu_Ai * w_i as (sparse) matrix."""
        if sp is not None:
            return self.nu_s.multiply(w[np.newaxis, :]).tocsr()
        return self.nu * w[np.newaxis, :]

    def matrix(self, method: str, T: float, p: float, X: np.ndarray) -> np.ndarray:
        g = self.gas
        g.TPX = T, p, X
        w = g.net_rates_of_progress
        P = self._scale(w)                                       # nu_Ai w_i
        S = g.n_species
        if method == "DRG":
            absP = abs(P)
            num = self._prod(absP, self.part_T)                  # sum_i |nu w| delta_Bi
            den = np.asarray(absP.sum(axis=1)).ravel()
            R = num / np.where(den > 0, den, np.inf)[:, None]
        elif method == "DRGEP":
            num = np.abs(self._prod(P, self.part_T))             # |sum_i nu w delta_Bi|
            pos = P.maximum(0) if sp is not None else np.maximum(P, 0)
            neg = (-P).maximum(0) if sp is not None else np.maximum(-P, 0)
            PA = np.asarray(pos.sum(axis=1)).ravel()
            CA = np.asarray(neg.sum(axis=1)).ravel()
            den = np.maximum(PA, CA)
            R = num / np.where(den > 0, den, np.inf)[:, None]
        elif method == "PFA":
            pos = P.maximum(0) if sp is not None else np.maximum(P, 0)
            neg = (-P).maximum(0) if sp is not None else np.maximum(-P, 0)
            PA = np.asarray(pos.sum(axis=1)).ravel()
            CA = np.asarray(neg.sum(axis=1)).ravel()
            den = np.maximum(PA, CA)
            den = np.where(den > 0, den, np.inf)[:, None]
            rp1 = self._prod(pos, self.part_T) / den
            rc1 = self._prod(neg, self.part_T) / den
            np.fill_diagonal(rp1, 0.0)
            np.fill_diagonal(rc1, 0.0)
            rp2 = rp1 @ rp1
            rc2 = rc1 @ rc1
            R = rp1 + rc1 + rp2 + rc2
        else:
            raise ValueError(method)
        np.fill_diagonal(R, 0.0)
        return np.clip(np.nan_to_num(R, nan=0.0, posinf=0.0), 0.0, 1.0)

    @staticmethod
    def path_scores(R: np.ndarray, sources: list[int], product: bool) -> np.ndarray:
        """Best path value from any source to every species.

        product=False: widest path (max over paths of the min edge)  -> DRG, PFA
        product=True : max over paths of the product of edges        -> DRGEP
        """
        S = R.shape[0]
        best = np.zeros(S)
        done = np.zeros(S, dtype=bool)
        heap = []
        for s in sources:
            best[s] = 1.0
            heapq.heappush(heap, (-1.0, s))
        while heap:
            negv, u = heapq.heappop(heap)
            if done[u]:
                continue
            done[u] = True
            cand = best[u] * R[u] if product else np.minimum(best[u], R[u])
            better = (cand > best) & ~done
            for v in np.nonzero(better)[0]:
                best[v] = cand[v]
                heapq.heappush(heap, (-cand[v], v))
        return best


# =============================================================================
# Reaction importance (for reaction pruning)
# =============================================================================
def reaction_key(r: ct.Reaction) -> str | None:
    """Optima++ REMOVE_REACTION string (species separated by '+', no '2H')."""
    def side(d):
        toks = []
        for s, n in d.items():
            if abs(n - round(n)) > 1e-9:
                return None
            toks += [s] * int(round(n))
        return toks
    lhs, rhs = side(r.reactants), side(r.products)
    if lhs is None or rhs is None:
        return None
    tb = r.third_body.name if getattr(r, "third_body", None) is not None else None
    if tb:
        lhs.append(tb)
        rhs.append(tb)
    return "+".join(lhs) + "=" + "+".join(rhs)


def canonical_group(key: str) -> str:
    """Optima++ removes duplicates and reverse-written copies together."""
    l, r = key.split("=")
    a, b = "+".join(sorted(l.split("+"))), "+".join(sorted(r.split("+")))
    return "=".join(sorted([a, b]))


def reaction_importance(gas: ct.Solution, states, retained_idx: np.ndarray) -> np.ndarray:
    """max over states and retained species A of |nu_Ai w_i| / max(P_A, C_A)."""
    nu = np.asarray(gas.product_stoich_coeffs, float) - np.asarray(gas.reactant_stoich_coeffs, float)
    nu = nu[retained_idx]
    imp = np.zeros(gas.n_reactions)
    for T, p, X in states:
        gas.TPX = T, p, X
        P = nu * gas.net_rates_of_progress[np.newaxis, :]
        den = np.maximum(np.clip(P, 0, None).sum(1), np.clip(-P, 0, None).sum(1))
        den = np.where(den > 0, den, np.inf)
        imp = np.maximum(imp, (np.abs(P) / den[:, None]).max(axis=0))
    return imp


# =============================================================================
# Isomer lumping
# =============================================================================
def isomer_groups(gas, states, candidates: set, thermo_tol: float, min_carbon: int,
                  share_tol: float = 0.7):
    """Groups of lumpable isomers among `candidates`.
    states: [(dataset label, (T, p, X))]. Returns [(rep, {member: share}, variability)]:
    share = member's fraction of the lumped pool, averaged over the datasets in which the pool
    is present (each dataset weighted equally); rep = most abundant member; variability = the
    largest |ln(dataset share / mean share)| of any member (the shares must be roughly constant
    for lumping to be valid; short-lived isomers fail this). Excluded from a group: members whose Gibbs energy
    differs from the rep's by more than thermo_tol*RT (600-1500 K), and members linked to
    another group member by an isomerisation reaction (lumping would delete that step,
    e.g. RO2 <-> QOOH). Groups with variability > share_tol are dropped."""
    from collections import defaultdict
    by_comp = {}
    for n in candidates:
        sp = gas.species(n)
        if sp.composition.get("C", 0) < min_carbon:
            continue
        key = tuple(sorted((e, int(round(v))) for e, v in sp.composition.items() if v))
        by_comp.setdefault(key, []).append(n)
    linked = defaultdict(set)                    # direct isomerisation partners
    for r in gas.reactions():
        rs = [k for k in r.reactants if k != "M"]
        ps = [k for k in r.products if k != "M"]
        if len(rs) == 1 and len(ps) == 1 and sum(r.reactants.values()) == 1 \
                and sum(r.products.values()) == 1:
            linked[rs[0]].add(ps[0])
            linked[ps[0]].add(rs[0])
    labels = sorted({lab for lab, _ in states})
    X = np.array([st[2] for _, st in states]) if states else np.zeros((0, gas.n_species))
    lab = np.array([lab for lab, _ in states])
    Ts = np.linspace(600.0, 1500.0, 10)

    def g_rt(n):
        th = gas.species(n).thermo
        return np.array([(th.h(T) - T * th.s(T)) / (ct.gas_constant * T) for T in Ts])

    def shares(members):
        idx = [gas.species_index(m) for m in members]
        per = []
        for L in labels:
            sel = lab == L
            pool = X[sel][:, idx].sum(axis=1)
            if len(pool) == 0 or pool.max() <= 0:
                continue
            on = pool > 0.01 * pool.max()
            per.append((X[sel][on][:, idx] / pool[on, None]).mean(axis=0))
        if not per:
            return np.full(len(members), 1.0 / len(members)), 0.0
        per = np.maximum(np.array(per), 1e-12)
        mean = per.mean(axis=0)
        # relative (log) spread: a member whose share changes by orders of magnitude between
        # conditions (short-lived radical) cannot be represented by one constant share
        return mean, float(np.max(np.abs(np.log(per / mean))))

    out = []
    for comp, members in by_comp.items():
        if len(members) < 2:
            continue
        f0, _ = shares(members)
        order = [members[i] for i in np.argsort(-f0)]
        rep = order[0]
        g0 = g_rt(rep)
        keep = [rep]
        for m in order[1:]:
            if np.max(np.abs(g_rt(m) - g0)) > thermo_tol:
                continue
            if linked[m] & set(keep):
                continue
            keep.append(m)
        if len(keep) < 2:
            continue
        f, var = shares(keep)
        if var > share_tol:
            continue
        f = np.maximum(f, 1e-6)
        out.append((rep, {m: float(v) for m, v in zip(keep, f / f.sum())}, var))
    return out

def _fit_arrhenius(T, k):
    """Modified Arrhenius fit (SI) of k(T) > 0: returns (A, b, Ea[J/kmol]) and max rel. error."""
    M = np.vstack([np.ones_like(T), np.log(T), -1.0 / (ct.gas_constant * T)]).T
    c, *_ = np.linalg.lstsq(M, np.log(k), rcond=None)
    err = float(np.max(np.abs(np.exp(M @ c) / k - 1.0)))
    return math.exp(c[0]), float(c[1]), float(c[2]), err


def _arr_entry(A, b, Ea, order):
    """YAML rate-constant with explicit SI units (A in (m^3/kmol)^(order-1)/s)."""
    u = "1/s" if order == 1 else ("m^3/kmol/s" if order == 2 else f"m^{3 * (order - 1)}/kmol^{order - 1}/s")
    return {"A": f"{A:.6e} {u}", "b": round(b, 6), "Ea": f"{Ea:.6e} J/kmol"}


def _reverse_entry(gas, i, rx):
    """Explicit reverse of reversible reaction i (Arrhenius, three-body or PLOG) computed from
    the ORIGINAL thermochemistry, so lumping cannot change it. None if not possible."""
    r = gas.reaction(i)
    T = np.linspace(300.0, 2500.0, 45)
    Kc = np.empty_like(T)
    for j, Tj in enumerate(T):
        gas.TP = Tj, ct.one_atm
        Kc[j] = gas.equilibrium_constants[i]
    order = sum(r.products.values()) + (1 if r.reaction_type.startswith("three-body") else 0)
    typ = r.reaction_type
    out = {k: v for k, v in rx.items() if k in ("efficiencies", "default-efficiency")}
    if typ in ("Arrhenius", "three-body-Arrhenius"):
        k = np.array([r.rate(Tj) for Tj in T]) / Kc
        if np.any(~np.isfinite(k)) or np.any(k <= 0):
            return None
        A, b, Ea, err = _fit_arrhenius(T, k)
        if err > 0.15:
            return None
        if typ.startswith("three-body"):
            out["type"] = "three-body"
        out["rate-constant"] = _arr_entry(A, b, Ea, order)
        return out
    if typ == "pressure-dependent-Arrhenius":
        byP = {}
        for P, arr in r.rate.rates:
            byP.setdefault(P, []).append(arr)
        ents = []
        for P in sorted(byP):
            k = np.array([sum(a(Tj) for a in byP[P]) for Tj in T]) / Kc
            if np.any(~np.isfinite(k)) or np.any(k <= 0):
                return None
            A, b, Ea, err = _fit_arrhenius(T, k)
            if err > 0.15:
                return None
            e = _arr_entry(A, b, Ea, order)
            e = {"P": f"{P:.6e} Pa", **e}
            ents.append(e)
        out["type"] = "pressure-dependent-Arrhenius"
        out["rate-constants"] = ents
        return out
    return None


def _scale_rate(rx: dict, factor: float):
    """Multiply the rate of a YAML reaction entry by factor (all rate expressions)."""
    if factor == 1.0:
        return

    def mul(v):
        if isinstance(v, str):                   # "1.0e+10 m^3/kmol/s"
            num, _, unit = v.strip().partition(" ")
            return f"{float(num) * factor:.6e} {unit}".strip()
        return float(v) * factor
    for k in ("rate-constant", "low-P-rate-constant", "high-P-rate-constant"):
        if k in rx and isinstance(rx[k], dict) and "A" in rx[k]:
            rx[k] = dict(rx[k], A=mul(rx[k]["A"]))
    if rx.get("rate-constants"):
        rx["rate-constants"] = [dict(e, A=mul(e["A"])) if "A" in e else e
                                for e in rx["rate-constants"]]
    if rx.get("type") == "Chebyshev" and "data" in rx:
        rx["data"][0][0] = float(rx["data"][0][0]) + math.log10(factor)


def build_lumped(yaml_file: Path, groups: list, out_inp: Path,
                 drop_share: float = 0.0) -> tuple[int, int]:
    """Write a lumped CHEMKIN mechanism. groups: [(rep, {member: share})].
    Reactions of the representatives only stay reversible (forward scaled by the share).
    Reversible reactions with a lumped-away member become forward + explicit reverse (from the
    original thermochemistry), and a direction consuming lumped-away members whose pool share
    is below drop_share is dropped."""
    import yaml as _yaml
    from collections import Counter

    class _Loader(_yaml.SafeLoader):           # species like NO, Y must stay strings
        pass
    _Loader.yaml_implicit_resolvers = {
        k: [(tag, rx_) for tag, rx_ in v if tag != "tag:yaml.org,2002:bool"]
        for k, v in _yaml.SafeLoader.yaml_implicit_resolvers.items()}
    d = _yaml.load(Path(yaml_file).read_text(), Loader=_Loader)
    rmap, share = {}, {}
    for rep, mem in groups:
        for m, f in mem.items():
            rmap[m] = rep
            share[m] = f
    gone = {m for m, r in rmap.items() if m != r}
    phase = d["phases"][0]
    phase["species"] = [n for n in phase["species"] if n not in gone]
    d["species"] = [sp for sp in d["species"] if sp["name"] not in gone]
    eq_split = re.compile(r"\s*(<=>|=>|=)\s*")

    def parse_side(txt):
        c, extra = Counter(), []
        for tok in txt.split(" + "):
            tok = tok.strip()
            if not tok:
                continue
            if tok.startswith("(+") or tok == "M":
                extra.append(tok)
                continue
            m = re.match(r"^(\d+(?:\.\d+)?)\s+(\S+)$", tok)
            n, nm = (float(m.group(1)), m.group(2)) if m else (1.0, tok)
            if " (+" in nm:
                nm, coll = nm.split(" (+", 1)
                extra.append("(+" + coll)
            c[nm] += n
        return c, extra

    def side_text(c, extra):
        parts = [(nm if v == 1 else f"{v:g} {nm}") for nm, v in c.items()]
        txt = " + ".join(parts)
        for e in extra:
            txt += (" " + e) if e.startswith("(+") else (" + " + e)
        return txt

    gas0 = ct.Solution(str(yaml_file))
    expanded = []
    for i, rx in enumerate(d["reactions"]):
        lhs, arrow, rhs = eq_split.split(rx["equation"], maxsplit=1)
        rc, re_ = parse_side(lhs)
        pc, pe = parse_side(rhs)
        f_r = math.prod(share[nm] ** v for nm, v in rc.items() if nm in share)
        f_p = math.prod(share[nm] ** v for nm, v in pc.items() if nm in share)
        gone_in = any(nm in gone for nm in list(rc) + list(pc))
        reversible = arrow in ("<=>", "=") and gas0.reaction(i).reversible
        if gone_in and f_r < drop_share and (not reversible or f_p < drop_share):
            continue                             # negligible in both directions
        if gone_in and reversible and f_r < drop_share:
            rev = _reverse_entry(gas0, i, rx)    # only the reverse direction matters
            if rev is not None:
                rv = dict(rev)
                rv["equation"] = f"{rhs} => {lhs}"
                expanded.append((rv, rhs, "=>", lhs))
                continue
        rev = None
        if gone_in and reversible and f_p >= drop_share:
            rev = _reverse_entry(gas0, i, rx)
        elif gone_in and reversible:             # reverse consumes a minor isomer: negligible
            fwd = dict(rx)
            fwd["equation"] = f"{lhs} => {rhs}"
            fwd.pop("duplicate", None)
            expanded.append((fwd, lhs, "=>", rhs))
            continue
        if rev is None:
            expanded.append((rx, lhs, arrow, rhs))
            continue
        # irreversible forward + explicit reverse: each side is scaled by its own shares and the
        # equilibrium of the original (unlumped) species is preserved
        fwd = dict(rx)
        fwd["equation"] = f"{lhs} => {rhs}"
        fwd.pop("duplicate", None)
        rv = dict(rev)
        rv["equation"] = f"{rhs} => {lhs}"
        expanded.append((fwd, lhs, "=>", rhs))
        expanded.append((rv, rhs, "=>", lhs))
    new_rx, keys = [], []
    for rx, lhs, arrow, rhs in expanded:
        rc, re_ = parse_side(lhs)
        pc, pe = parse_side(rhs)
        fac = 1.0
        for nm, v in rc.items():
            if nm in share:
                fac *= share[nm] ** v
        rc2, pc2 = Counter(), Counter()
        for nm, v in rc.items():
            rc2[rmap.get(nm, nm)] += v
        for nm, v in pc.items():
            pc2[rmap.get(nm, nm)] += v
        if rc2 == pc2:
            continue                             # isomerisation inside a lumped group
        if rc2 != rc or pc2 != pc:
            rx["equation"] = side_text(rc2, re_) + f" {arrow} " + side_text(pc2, pe)
        _scale_rate(rx, fac)
        eff = rx.get("efficiencies")
        if eff:
            for m in [k for k in eff if k in gone]:
                v = eff.pop(m)
                eff[rmap[m]] = max(eff.get(rmap[m], 1.0), v)
        coll = " ".join(sorted(re_ + pe)) + "|" + rx.get("type", "")
        k1 = (tuple(sorted(rc2.items())), tuple(sorted(pc2.items())), coll)
        k2 = (k1[1], k1[0], coll) if arrow == "<=>" or arrow == "=" else None
        new_rx.append(rx)
        keys.append((k1, k2))
    seen = {}
    for i, (k1, k2) in enumerate(keys):
        seen.setdefault(k1, []).append(i)
    dup = set()
    for i, (k1, k2) in enumerate(keys):
        if len(seen[k1]) > 1:
            dup.update(seen[k1])
        if k2 is not None and k2 in seen and k2 != k1:
            dup.update(seen[k2])
            dup.add(i)
    for i in dup:
        new_rx[i]["duplicate"] = True
    for i, rx in enumerate(new_rx):            # a declared duplicate that lost its partner
        if rx.get("duplicate") and i not in dup:
            k1, k2 = keys[i]
            if len(seen[k1]) == 1 and not (k2 is not None and k2 in seen):
                rx.pop("duplicate", None)
    d["reactions"] = new_rx
    tmp = out_inp.with_suffix(".yaml")
    tmp.write_text(_yaml.safe_dump(d, sort_keys=False))
    gas = ct.Solution(str(tmp))
    if out_inp.exists():
        out_inp.unlink()
    gas.write_chemkin(str(out_inp), overwrite=True, quiet=True)
    return gas.n_species, gas.n_reactions


# =============================================================================
# Reduction driver
# =============================================================================
class Reducer:
    def __init__(self, cfg: Config, resume=False):
        self.cfg = cfg
        self.run = make_runner(cfg, resume)
        self.root = self.run.root
        self.ref_tag = f"{cfg.name}_ref"
        self.ref_results: dict = {}
        self.history: list[dict] = []
        self.cache_file = self.root / "evaluations.json"
        self.cache = json.loads(self.cache_file.read_text()) if (resume and self.cache_file.exists()) else {}
        self.count = 0
        self.ref_states: dict = {}
        self.ck_root = self.root.parent / "_checkpoints"
        self.ck_key = None
        if cfg.checkpoints and not any(t.metric == "errf" for t in cfg.targets):
            self.ck_key = self._checkpoint_key()

    # ---------------------------------------------------------- checkpoints
    def _checkpoint_key(self) -> str:
        """Everything the detailed-mechanism simulations depend on (not tolerances/methods)."""
        c = self.cfg
        h = hashlib.md5()
        for f in (c.mech_file, c.tran_file):
            if f and Path(f).exists():
                h.update(Path(f).read_bytes())
        for t in c.targets:
            x = Path(t.xml)
            h.update(f"|{t.xml}:{','.join(map(str, t.points))}:{t.solver}:"
                     f"{self.run._target_kind(t)}".encode())
            if x.exists():
                h.update(hashlib.md5(x.read_bytes()).digest())
        h.update(f"|{c.flame_db}|{c.job_time_limit}|{c.settings_tag}|"
                 f"{';'.join(c.extra_mechtest_lines)}".encode())
        if self.run.backend != "optima":       # optima keys stay as they were
            h.update(f"|backend:{self.run.backend}".encode())
        return h.hexdigest()[:12]

    def _ck_eval_dir(self) -> Path:
        d = self.ck_root / "evals" / self.ck_key
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ------------------------------------------------------------ reference
    def reference(self):
        print("\n=== 1. Reference simulations with the detailed mechanism ===")
        self.run.prepare_flame_db()
        ckd = self.ck_root / "ref" / self.ck_key if self.ck_key else None
        if ckd and (ckd / "meta.json").exists():
            meta = json.loads((ckd / "meta.json").read_text())
            print(f"  [checkpoint {self.ck_key}] reference run reused (made by job "
                  f"'{meta['job']}', {meta['date']})")
            self.ref_out = None
            ref_time = meta["runtime"]
            self.ref_results = {(k[0], int(k[1]), k[2]): float(v) for k, v in meta["results"]}
            self.ref_states = {(k[0], int(k[1])): ckd / "states" / f for k, f in meta["states"]}
            yml = ckd / "mech.yaml"
        else:
            inp = self.run.write_input(self.ref_tag, save_states=True, need_yaml=True,
                                       results_to_xml=True)
            out = self.run.run(inp, "detailed mechanism")
            self.ref_out = out
            ref_time = self.run.last_runtime
            if ref_time < 1:                     # resumed: estimate from Optima++'s runtimes.txt
                ref_time = self.run.runtime_estimate(out)
            self.ref_results = self.run.read_results(out, self.ref_tag)
            self.ref_states = self.run.state_files(out)
            yml = self.run.yaml_path(self.ref_tag)
            if not yml.exists() or yml.stat().st_size == 0:
                yml = cantera_fallback(self.cfg.mech_file, self.root / "compiled")
            if ckd and self.ref_results:
                (ckd / "states").mkdir(parents=True, exist_ok=True)
                st = []
                for (x, p_), f in self.ref_states.items():
                    fn = f"{x}_p{p_}.csv"
                    shutil.copy(f, ckd / "states" / fn)
                    st.append([[x, p_], fn])
                if Path(yml).exists():
                    shutil.copy(yml, ckd / "mech.yaml")
                meta = dict(job=self.cfg.name, date=time.strftime("%Y-%m-%d %H:%M"),
                            runtime=ref_time, mech=self.cfg.mech_file,
                            results=[[list(k), v] for k, v in self.ref_results.items()],
                            states=st)
                (ckd / "meta.json").write_text(json.dumps(meta))
                print(f"  [checkpoint {self.ck_key}] reference run stored")
        if not self.cfg.timeout:
            self.run.auto_timeout = max(120.0, self.cfg.timeout_factor * ref_time)
            print(f"  Time limit per candidate run: {self.run.auto_timeout:.0f} s "
                  f"({self.cfg.timeout_factor:g} x reference)")
        if not self.ref_results:
            sys.exit("The reference simulation produced no results - check the log above.")
        failed = [k for k, v in self.ref_results.items() if not np.isfinite(v)]
        if failed:
            print(f"  [warning] {len(failed)} reference points failed and will be ignored: {failed[:5]}")
        # points whose reference simulation failed entirely (e.g. over TIME_LIMIT) are dropped
        # from the targets, so candidate runs do not spend time on them
        ok = {(k[0], k[1]) for k, v in self.ref_results.items() if np.isfinite(v)}
        dropped = []
        for t in self.cfg.targets:
            keep = [p for p in t.points if (t.xml_id, p) in ok]
            dropped += [f"{t.xml_id} p{p}" for p in t.points if p not in keep]
            t.points = keep
        if dropped:
            self.cfg.targets = [t for t in self.cfg.targets if t.points]
            print(f"  Dropped {len(dropped)} target points without a reference result: "
                  + ", ".join(dropped))
        self.gas = ct.Solution(str(yml))
        print(f"  Detailed mechanism: {self.gas.n_species} species, {self.gas.n_reactions} reactions")

    # ------------------------------------------------------------- analysis
    def analyse(self):
        cfg, gas = self.cfg, self.gas
        print(f"\n=== 2. Species importance with {cfg.method} ===")
        files = self.ref_states
        all_states, initial = [], set()
        per_target_species = {}
        for t in cfg.targets:
            for p in t.points:
                csv = files.get((t.xml_id, p))
                if csv is None:
                    print(f"  [warning] no state file for {t.xml_id} point {p}")
                    continue
                st, ini = load_states(csv, gas, cfg)
                initial |= ini
                all_states.append((t, st))
                per_target_species[(t.xml_id, p)] = t.species
        if not all_states:
            sys.exit("No state files were found in the debug folder of the reference run.")
        self.states = [s for _, sts in all_states for s in sts]
        print(f"  {len(self.states)} sampled states from {len(all_states)} simulations")

        unknown = [s for s in cfg.target_species + cfg.keep_species if s not in gas.species_names]
        if unknown:
            close = {u: [s for s in gas.species_names if u.upper() in s.upper()][:6] for u in unknown}
            sys.exit(f"Target/keep species not in mechanism: {unknown}. Similar names: {close}")
        protected = set(cfg.target_species) | set(cfg.keep_species) | initial
        ruled = set()
        if cfg.keep_min_C > 0:
            for sp_ in gas.species():
                nC = sp_.composition.get("C", 0)
                if nC >= cfg.keep_min_C and (cfg.keep_max_C <= 0 or nC <= cfg.keep_max_C) and \
                        sp_.composition.get("O", 0) >= cfg.keep_min_O:
                    ruled.add(sp_.name)
        if cfg.keep_regex:
            rx = re.compile(cfg.keep_regex)
            ruled |= {n for n in gas.species_names if rx.search(n)}
        if ruled:
            print(f"  Keep rule (C {cfg.keep_min_C}-{cfg.keep_max_C or 'any'}, O>={cfg.keep_min_O}, regex='{cfg.keep_regex}') "
                  f"protects {len(ruled)} species"
                  + (" (+ their dependencies)" if cfg.keep_as_sources else ""))
            (self.root / "protected_by_rule.txt").write_text("\n".join(sorted(ruled)) + "\n")
        self.all_states = all_states
        self.initial = initial
        if cfg.sel_enabled:
            # candidate core: protected only after the core stage decided which part is needed
            self.core_candidates = ruled - protected
            self.core_rule = ruled
            self.protected = protected
            self._analyse_core()
            return
        protected |= ruled
        self.protected = protected
        shown = sorted(protected - ruled)
        print(f"  Protected species (targets, keep list, initial mixture): {shown}"
              + (f" + {len(ruled)} by keep rule" if ruled else ""))

        # keep-rule species are also sources: everything they need is kept with them
        score = self._graph_scores(lambda t: set(cfg.target_species) | set(t.species)
                                   | (ruled if cfg.keep_as_sources else set()))
        self._finish_scores(score, protected)

    # ------------------------------------------------------- graph helpers
    def _graph_scores(self, sources_of, label="graph analysis") -> np.ndarray:
        """Max over all sampled states of the path score from sources_of(target)."""
        cfg, gas = self.cfg, self.gas
        ckf = None
        if self.ck_key:
            sig = "|".join(f"{t.xml_id}:{','.join(map(str, t.points))}:"
                           f"{','.join(sorted(sources_of(t)))}" for t, _ in self.all_states)
            hk = hashlib.md5(f"{self.ck_key}|{cfg.method}|{cfg.sample_dT}|{cfg.sample_log_t}|"
                             f"{cfg.sample_max}|{' '.join(gas.species_names)}|{sig}".encode())
            ckf = self.ck_root / "scores" / f"{self.ck_key}_{hk.hexdigest()[:12]}.npy"
            if ckf.exists():
                print(f"  {label}: [checkpoint] scores reused ({ckf.name})")
                return np.load(ckf)
        if not hasattr(self, "_an"):
            self._an = GraphAnalyzer(gas)
        product = cfg.method == "DRGEP"
        score = np.zeros(gas.n_species)
        t0 = time.time()
        k = 0
        for t, sts in self.all_states:
            src = [gas.species_index(s) for s in sources_of(t)]
            for (T, p, X) in sts:
                R = self._an.matrix(cfg.method, T, p, X)
                score = np.maximum(score, self._an.path_scores(R, src, product))
                k += 1
                if k % max(1, len(self.states) // 10) == 0:
                    print(f"  {label}: {k}/{len(self.states)} states "
                          f"({time.time() - t0:.0f} s)", flush=True)
        print(f"  {label} finished: {k} states in {time.time() - t0:.0f} s")
        if ckf is not None:
            ckf.parent.mkdir(parents=True, exist_ok=True)
            np.save(ckf, score)
        return score

    def _finish_scores(self, score: np.ndarray, protected: set, removed_core=(), suffix=""):
        cfg, gas = self.cfg, self.gas
        for s in protected:
            score[gas.species_index(s)] = np.inf
        for s in removed_core:                  # core species dropped by the core stage
            score[gas.species_index(s)] = -1.0  # -> removed at every threshold
        self.score = score
        df = pd.DataFrame({"species": gas.species_names, "score": score})
        df = df.sort_values("score", ascending=False)
        fn = self.root / f"species_scores_{cfg.method}{suffix}.csv"
        df.to_csv(fn, index=False)
        print(f"  Species scores written to {fn}")
        for eps in (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.001):
            print(f"    eps = {eps:<6} -> {int((score >= eps).sum()):4d} species retained")

    # ---------------------------------------------------- selective: core
    def _analyse_core(self):
        """Score the candidate core species by their importance for the fuel (core sources)."""
        cfg, gas = self.cfg, self.gas
        cand = self.core_candidates
        # default sources: target species that match the keep rule (the fuel(s))
        src = list(cfg.sel_sources) or [s for s in cfg.target_species if s in self.core_rule] \
            or list(cfg.target_species)
        bad = [s for s in src if s not in gas.species_names]
        if bad:
            sys.exit(f"selective.core_sources not in mechanism: {bad}")
        self.core_sources = src
        sc = self._graph_scores(lambda t: set(src), label="core graph analysis")
        self.core_score = {s: sc[gas.species_index(s)] for s in cand}
        for s in src:                           # the sources themselves are always kept
            self.core_score[s] = np.inf
        print(f"  Selective reduction: {len(self.core_score)} candidate core species "
              f"(keep rule + core sources), core sources {src}")
        df = pd.DataFrame(sorted(self.core_score.items(), key=lambda kv: -kv[1]),
                          columns=["species", "core_score"])
        df.to_csv(self.root / f"core_scores_{cfg.method}.csv", index=False)
        v = np.array(list(self.core_score.values()))
        print(f"  Core scores written to {self.root / f'core_scores_{cfg.method}.csv'}")
        for eps in (0.1, 0.05, 0.01, 0.005, 1e-3, 1e-4, 1e-5, 0.0):
            print(f"    core eps = {eps:<6g} -> {int((v >= eps).sum() if eps else (v > 0).sum()):4d}"
                  f" of {len(v)} core species")

    def core_stage(self) -> tuple[set, list]:
        """Choose the core: the candidate species the fuel chemistry actually needs.

        The base chemistry stays complete here, so every error comes from the core
        alone. The core may use only error_share x tolerance; the rest of the error
        budget is left for the base reduction.
        """
        cfg = self.cfg
        share = cfg.sel_error_share
        print(f"\n=== 3a. Core stage (fuel sub-mechanism, {share:g} x tolerance) ===")
        cs = self.core_score

        def removal(eps):
            return sorted(s for s, v in cs.items() if v < eps)

        if cfg.sel_eps is not None:
            rem = removal(cfg.sel_eps) if cfg.sel_eps > 0 else sorted(s for s, v in cs.items() if v <= 0)
            ok, errs, _ = self.evaluate(rem, label=f"core eps={cfg.sel_eps:g}", tol_scale=share)
            if not ok:
                print(f"  [warning] the fixed core_eps exceeds {share:g} x tolerance "
                      f"(max error {max(errs.values()):.3g}); continuing with it anyway.")
            best = rem
        else:
            vals = np.unique([v for v in cs.values() if np.isfinite(v)])
            cands = np.concatenate([[0.0], vals[vals > 0]])   # 0: drop only unreachable ones
            # bisection for the largest core threshold that passes (index = threshold rank)
            good_i, bad_i = -1, len(cands)
            i = int(np.clip(np.searchsorted(cands, 1e-3), 0, len(cands) - 1))
            best = None
            for _ in range(cfg.sel_max_evaluations):
                eps = cands[i]
                rem = removal(eps) if eps > 0 else sorted(s for s, v in cs.items() if v <= 0)
                ok, _, _ = self.evaluate(rem, label=f"core eps={eps:.3g}", tol_scale=share)
                if ok:
                    good_i = i
                    if best is None or len(rem) > len(best):
                        best = rem
                else:
                    bad_i = i
                nxt = i // 2 if good_i < 0 else (good_i + bad_i) // 2
                if good_i < 0 and i == 0:
                    break
                if nxt in (good_i, bad_i, i):
                    break
                i = nxt
            if best is None:
                print("  Even the full candidate core failed?! Keeping all candidates.")
                best = []
        core = set(cs) - set(best)
        print(f"  Core: {len(core)} of {len(cs)} candidate species kept, {len(best)} dropped")
        (self.root / "core_species.txt").write_text("\n".join(sorted(core)) + "\n")
        (self.root / "core_dropped.txt").write_text("\n".join(best) + "\n")
        self.core = core
        return core, best

    def rescore_base(self, core: set, removed_core: list):
        """Scores of the base chemistry: everything the targets AND the retained core need."""
        cfg = self.cfg
        extra = core if cfg.sel_core_as_sources else set()
        print(f"\n=== 3b. Base chemistry scores (sources: targets"
              + (f" + {len(core)} core species" if extra else "") + ", core protected) ===")
        sc = self._graph_scores(lambda t: set(cfg.target_species) | set(t.species) | extra,
                                label="base graph analysis")
        self.protected = self.protected | core
        self._finish_scores(sc, self.protected, removed_core, suffix="_base")

    # ----------------------------------------------------------- evaluation
    def _errors(self, res: dict, out: Path) -> dict:
        """Error per target dataset (max over its points/species), each with its own metric."""
        cfg = self.cfg
        metric = {t.xml_id: t.metric for t in cfg.targets}
        errs = {t.xml_id: 0.0 for t in cfg.targets}
        if any(m == "errf" for m in metric.values()):
            e = self.run.read_errf(out)
            for k, m in metric.items():
                if m == "errf":
                    errs[k] = e.get(k, float("inf"))
        floor = {}
        if cfg.error_floor > 0:
            for key, ref in self.ref_results.items():
                if np.isfinite(ref):
                    k = (key[0], key[2])
                    floor[k] = max(floor.get(k, 0.0), cfg.error_floor * abs(ref))
        for key, ref in self.ref_results.items():
            if key[0] not in errs or not np.isfinite(ref) or metric[key[0]] == "errf":
                continue
            val = res.get(key, float("nan"))
            fl = floor.get((key[0], key[2]), 0.0)
            if not np.isfinite(val):
                e = float("inf")
            elif abs(ref) < fl:                 # trace level: absolute error vs the floor
                e = abs(val - ref) / fl
            elif metric[key[0]] == "log":
                e = abs(math.log(max(val, 1e-300) / max(ref, 1e-300))) if ref > 0 and val > 0 \
                    else abs(val - ref) / max(abs(ref), 1e-30)
            else:
                e = abs(val - ref) / max(abs(ref), 1e-30)
            errs[key[0]] = max(errs[key[0]], e)
        return errs

    def evaluate(self, remove_species: list[str], remove_reactions: list[str] = (),
                 label: str = "", save_states=False, tol_scale: float = 1.0,
                 mech_file: str | None = None, n_species: int | None = None
                 ) -> tuple[bool, dict, str]:
        """mech_file: simulate this mechanism file (e.g. a lumped one) instead of the detailed
        one with REMOVE_* lines; n_species: its species count (for names and logs)."""
        cfg = self.cfg
        # the simulated target set is part of the key (tolerances are not: pass/fail is
        # re-evaluated from the stored errors, so tolerances can be changed on --resume)
        if len(cfg.solvers) == 1:     # same key as before the per-dataset solver option
            tsig = ";".join(f"{t.xml}:{','.join(map(str, t.points))}:{t.metric}" for t in cfg.targets)
            key = tsig + "|" + cfg.solvers[0]
        else:
            key = ";".join(f"{t.xml}:{','.join(map(str, t.points))}:{t.metric}:{t.solver}"
                           for t in cfg.targets)
        if cfg.flame_db and self.run.backend == "optima":   # flame results depend on the guesses
            key += "|fdb:" + cfg.flame_db
        if self.run.backend != "optima":
            key += "|backend:" + self.run.backend
        if mech_file:
            key += "|mech:" + hashlib.md5(Path(mech_file).read_bytes()).hexdigest()
        h = hashlib.md5((" ".join(sorted(remove_species)) + "|" +
                         " ".join(sorted(remove_reactions)) + "|" + key).encode()).hexdigest()[:8]
        n_sp = n_species if n_species is not None else self.gas.n_species - len(remove_species)
        tag = f"{cfg.name}_{n_sp}sp_{h}"
        ckj = self._ck_eval_dir() / f"{h}.json" if self.ck_key else None
        if h not in self.cache and not save_states and ckj is not None and ckj.exists():
            c = json.loads(ckj.read_text())
            res = {(k[0], int(k[1]), k[2]): float(v) for k, v in c["results"]}
            errs = self._errors(res, None)
            ok = all(errs[t.xml_id] <= t.tolerance * tol_scale for t in cfg.targets)
            mp = self.run.mech_path(tag)
            if not mp.exists() and ckj.with_suffix(".inp").exists():
                mp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ckj.with_suffix(".inp"), mp)
            rec = dict(tag=tag, label=label, n_species=n_sp, n_reactions=c["n_reactions"], ok=ok,
                       max_err=max(errs.values()), errors=errs, removed=len(remove_species),
                       removed_reactions=len(remove_reactions), checkpoint=True)
            self.cache[h] = rec
            self.history.append(rec)
            self.cache_file.write_text(json.dumps(self.cache, indent=1))
            print(f"  [{label}] {n_sp} species, {c['n_reactions']} reactions: [checkpoint] "
                  + ", ".join(f"{k}={v:.3g}" for k, v in errs.items())
                  + f" -> {'OK' if ok else 'FAIL'}")
            return ok, errs, tag
        if h in self.cache and not save_states:
            c = self.cache[h]
            tol = {t.xml_id: t.tolerance * tol_scale for t in cfg.targets}
            ok = all(c["errors"].get(k, float("inf")) <= v for k, v in tol.items())
            c["ok"] = ok
            print(f"  [{label}] {n_sp} species: cached, max error = {c['max_err']:.3g} "
                  f"-> {'OK' if ok else 'FAIL'}")
            return ok, c["errors"], c["tag"]
        self.count += 1
        targets_from_ref = self.ref_tag + ".opp" if any(t.metric == "errf" for t in cfg.targets) \
            else None
        inp = self.run.write_input(tag, remove_species, remove_reactions,
                                   save_states=save_states, need_yaml=save_states,
                                   targets_from_ref=targets_from_ref, mech_file=mech_file)
        out = self.run.run(inp, f"{label}, {n_sp} species")
        res = self.run.read_results(out, tag)
        errs = self._errors(res, out) if res else {t.xml_id: float("inf") for t in cfg.targets}
        ok = all(errs[t.xml_id] <= t.tolerance * tol_scale for t in cfg.targets)
        mx = max(errs.values())
        n_rx = self._count_reactions(self.run.mech_path(tag))
        print(f"  [{label}] {n_sp} species, {n_rx} reactions: "
              + ", ".join(f"{k}={v:.3g}" for k, v in errs.items())
              + f" -> {'OK' if ok else 'FAIL'}")
        rec = dict(tag=tag, label=label, n_species=n_sp, n_reactions=n_rx, ok=ok,
                   max_err=mx, errors=errs, removed=len(remove_species),
                   removed_reactions=len(remove_reactions))
        self.cache[h] = rec
        self.history.append(rec)
        self.cache_file.write_text(json.dumps(self.cache, indent=1))
        if ckj is not None and res:
            ckj.write_text(json.dumps(dict(results=[[list(k), v] for k, v in res.items()],
                                           n_reactions=n_rx, job=cfg.name, label=label)))
            if self.run.mech_path(tag).exists():
                shutil.copy(self.run.mech_path(tag), ckj.with_suffix(".inp"))
        self._write_log()
        if not cfg.keep_optima_outputs and not save_states and out.exists():
            shutil.rmtree(out, ignore_errors=True)
        return ok, errs, tag

    def _write_log(self):
        """All evaluations of this job (including earlier sessions), in run order."""
        rows = [dict(v, removed_species_hash=k) for k, v in self.cache.items()]
        if rows:
            df = pd.DataFrame(rows)
            err = pd.json_normalize(df.pop("errors")).add_prefix("err_")
            pd.concat([df, err], axis=1).to_csv(self.root / "evaluation_log.csv", index=False)

    @staticmethod
    def _count_reactions(path: Path) -> int:
        if not path.exists():
            return -1
        try:
            n = 0
            in_r = False
            for line in path.read_text(errors="replace").splitlines():
                s = line.split("!")[0].strip()
                u = s.upper()
                if u.startswith("REAC"):
                    in_r = True
                    continue
                if in_r and u.startswith("END"):
                    break
                if in_r and "=" in s and not u.startswith(("LOW", "TROE", "SRI", "PLOG", "REV", "DUP", "CHEB")):
                    n += 1
            return n
        except Exception:
            return -1

    # ------------------------------------------------------ species search
    def removal_set(self, eps: float) -> list[str]:
        return [s for s, v in zip(self.gas.species_names, self.score) if v < eps]

    def threshold_search(self):
        cfg = self.cfg
        print(f"\n=== 3. Threshold search ({cfg.method}) ===")
        vals = np.unique(self.score[np.isfinite(self.score)])
        vals = vals[vals > 0]
        if len(vals) == 0:
            sys.exit("All species scores are zero - check the target species and state files.")
        # candidate thresholds = distinct score values (each gives a different mechanism)
        # Candidate thresholds = distinct score values, ascending. A larger index
        # means a larger threshold and a smaller mechanism. The error grows
        # (almost) monotonically with the index, so we bisect for the largest
        # index that still passes.
        cands = np.sort(vals)
        e0 = cfg.eps_start or {"DRG": 0.1, "PFA": 0.2, "DRGEP": 0.01}[cfg.method]
        i = int(np.clip(np.searchsorted(cands, e0), 0, len(cands) - 1))
        good_i, bad_i = -1, len(cands)
        best = None  # (eps, removed, tag)
        for _ in range(cfg.max_evaluations):
            eps = cands[i]
            removed = self.removal_set(eps)
            ok, _, tag = self.evaluate(removed, label=f"eps={eps:.3g}")
            if ok:
                good_i = i
                if best is None or len(removed) > len(best[1]):
                    best = (eps, removed, tag)
            else:
                bad_i = i
            if good_i < 0:                      # nothing passed yet -> smaller eps
                if i == 0:
                    break
                nxt = i // 2
            else:
                nxt = (good_i + bad_i) // 2
            if nxt in (good_i, bad_i, i):
                break
            i = nxt
        if best is None:
            print("  No skeletal mechanism met the tolerance; the smallest threshold failed too.")
            return None
        print(f"  Selected eps = {best[0]:.4g}: {self.gas.n_species - len(best[1])} species")
        self.eps = best[0]
        return best

    # ----------------------------------------------------- SA stage
    def sensitivity_stage(self, removed: list[str]):
        """Error-based species elimination after the graph threshold (DRGEPSA-like).
        1. every candidate is removed on its own; its induced error (max over targets of
           error/tolerance) ranks it, candidates that fail alone are dropped;
        2. candidates are accumulated in ranked order: with sa_batch, the whole remaining list
           is tried at once and, on failure, the largest passing prefix is found by bisection,
           the first failing species is skipped, and the search continues behind it."""
        cfg = self.cfg
        print("\n=== 4. Sensitivity analysis stage (error-based elimination) ===")
        names = self.gas.species_names
        lim = self.eps * cfg.sa_factor if cfg.sa_scope == "borderline" else np.inf
        cand = [(self.score[i], names[i]) for i in range(len(names))
                if names[i] not in removed and np.isfinite(self.score[i]) and self.score[i] < lim]
        cand.sort()
        cand = [s_ for _, s_ in cand][: cfg.sa_max_candidates]
        print(f"  {len(cand)} candidates ({cfg.sa_scope}, lowest scores first)")
        tol = {t.xml_id: t.tolerance for t in cfg.targets}
        n0 = self.count
        induced = []
        for s_ in cand:
            if self.count - n0 >= cfg.sa_max_evaluations:
                print("  [SA] evaluation cap reached while ranking")
                break
            ok, errs, _ = self.evaluate(removed + [s_], label=f"SA -{s_}")
            ratio = max(errs[k] / tol[k] for k in tol)
            induced.append((ratio, s_, ok))
        induced.sort()
        queue = [s_ for ratio, s_, ok in induced if ok]
        print(f"  {len(queue)} of {len(induced)} candidates pass on their own; accumulating")
        current = list(removed)
        if not cfg.sa_batch:
            fails = 0
            for s_ in queue:
                ok2, _, _ = self.evaluate(current + [s_], label=f"SA accumulate -{s_}")
                if ok2:
                    current.append(s_)
                    fails = 0
                else:
                    fails += 1
                    if fails >= 3:
                        break
        else:
            while queue and self.count - n0 < cfg.sa_max_evaluations:
                ok2, _, _ = self.evaluate(current + queue, label=f"SA batch -{len(queue)}")
                if ok2:
                    current += queue
                    break
                lo, hi = 0, len(queue)          # prefix lo passes, prefix hi fails
                while hi - lo > 1 and self.count - n0 < cfg.sa_max_evaluations:
                    mid = (lo + hi) // 2
                    ok3, _, _ = self.evaluate(current + queue[:mid], label=f"SA batch -{mid}")
                    if ok3:
                        lo = mid
                    else:
                        hi = mid
                current += queue[:lo]
                if hi - lo == 1:
                    print(f"  [SA] {queue[lo]} blocks further removal here - kept")
                    queue = queue[hi:]
                else:
                    break
        print(f"  SA stage removed {len(current) - len(removed)} more species "
              f"({self.count - n0} Optima++ runs)")
        return current

    # ----------------------------------------------------- reaction pruning
    def reaction_stage(self, removed_species: list[str]):
        cfg = self.cfg
        print("\n=== 5. Reaction pruning ===")
        ok, _, tag = self.evaluate(removed_species, label="skeletal + states", save_states=True)
        out = self.run.out_dir(self.run.root / "inputs" / f"{tag}.opp")
        yml = self.run.yaml_path(tag)
        if not yml.exists() and self.run.mech_path(tag).exists():
            try:                         # Optima++ wrote no Cantera file: convert the skeletal .inp
                yml = cantera_fallback(str(self.run.mech_path(tag)), self.run.root / "compiled")
            except (Exception, SystemExit) as e:
                print(f"  ck2yaml failed for the skeletal mechanism: {e}")
        if not yml.exists():
            print("  Could not build the Cantera version of the skeletal mechanism; skipping.")
            return []
        gas = ct.Solution(str(yml))
        files = self.run.state_files(out)
        states = []
        for csv in files.values():
            st, _ = load_states(csv, gas, cfg)
            states += st
        keep_idx = np.arange(gas.n_species)
        imp = reaction_importance(gas, states, keep_idx)
        core = getattr(self, "core", set()) if cfg.sel_protect_reactions else set()
        groups = {}
        n_core_rx = 0
        for i, r in enumerate(gas.reactions()):
            key = reaction_key(r)
            if key is None:
                continue
            if core and (set(r.reactants) | set(r.products)) & core:
                n_core_rx += 1                  # fuel sub-mechanism stays complete
                continue
            g = canonical_group(key)
            v, k0 = groups.get(g, (0.0, key))
            groups[g] = (max(v, imp[i]), k0)
        if core:
            print(f"  {n_core_rx} reactions of core species are protected (not pruned)")
        if not groups:
            print("  No removable reactions.")
            return []
        items = sorted(groups.values())          # ascending importance
        vals = np.array([v for v, _ in items])
        print(f"  {len(items)} removable reaction groups; importance quantiles: "
              f"10%={np.quantile(vals, .1):.2g} 50%={np.quantile(vals, .5):.2g}")
        good, bad = 0, len(items)
        best = []
        n = len(items) // 2
        for _ in range(cfg.rxn_max_evaluations):
            rem = [k for _, k in items[:n]]
            ok, _, _ = self.evaluate(removed_species, rem, label=f"remove {n} reactions "
                                                               f"(imp < {vals[n - 1]:.2g})")
            if ok:
                good, best = n, rem
            else:
                bad = n
            n = (good + bad) // 2
            if n == good:
                break
        print(f"  Reaction pruning removed {len(best)} reaction groups")
        return best

    # ------------------------------------------------------------ lumping
    def lumping_stage(self, removed_sp, removed_rx):
        cfg = self.cfg
        print("\n=== 6. Isomer lumping ===")
        ok, _, tag = self.evaluate(removed_sp, removed_rx, label="final + states", save_states=True)
        out = self.run.out_dir(self.run.root / "inputs" / f"{tag}.opp")
        yml = self.run.yaml_path(tag)
        if not yml.exists() and self.run.mech_path(tag).exists():
            yml = cantera_fallback(str(self.run.mech_path(tag)), self.run.root / "compiled")
        gas = ct.Solution(str(yml))
        states = []
        for (x, _p), csv in self.run.state_files(out).items():
            st, _ = load_states(csv, gas, cfg)
            states += [(x, v) for v in st]
        excluded = set(self.protected)
        if cfg.sel_enabled and not cfg.lump_include_core:
            excluded |= set(getattr(self, "core", set()))
        cand = set(gas.species_names) - excluded
        found = isomer_groups(gas, states, cand, cfg.lump_thermo_tol, cfg.lump_min_carbon,
                              cfg.lump_share_tol)
        if not found:
            print("  No lumpable isomer groups.")
            return None
        sc = dict(zip(self.gas.species_names, self.score))

        def risk(g):          # least variable shares first, then least important members
            rep, mem, var = g
            return (round(var, 2), max(float(sc.get(m, 0.0)) for m in mem if m != rep))
        found.sort(key=risk)
        groups = [(r, m) for r, m, _ in found]
        n_gone = sum(len(m) - 1 for _, m in groups)
        print(f"  {len(groups)} isomer groups ({n_gone} species could be lumped) among "
              f"{len(cand)} candidates (excluded: {len(excluded)} protected/core species)")
        ldir = self.root / "lumped"
        ldir.mkdir(exist_ok=True)

        def trial(k):
            sub = groups[:k]
            hsh = hashlib.md5(json.dumps(sub, sort_keys=True).encode()).hexdigest()[:8]
            f = ldir / f"lump_{k}g_{hsh}.inp"
            if not f.exists():
                build_lumped(yml, sub, f)
            nsp = gas.n_species - sum(len(m) - 1 for _, m in sub)
            ok_, errs_, tag_ = self.evaluate([], [], label=f"lump {k} groups", mech_file=str(f),
                                             n_species=nsp)
            return ok_, f, nsp, errs_

        good, bad, best = 0, len(groups) + 1, None
        k = len(groups)
        for _ in range(cfg.lump_max_evaluations):
            try:
                ok_, f, nsp, errs_ = trial(k)
            except Exception as e:                  # unbuildable mechanism counts as failure
                print(f"  [lump {k} groups] could not build the mechanism: {e}")
                ok_ = False
            if ok_:
                good, best = k, (f, nsp, errs_)
            else:
                bad = k
            k = (good + bad) // 2
            if k == good or k <= 0:
                break
        if not best:
            print("  No lumping passed the tolerances.")
            return None
        f, nsp, errs = best
        rows = [dict(rep=r, member=m, share=round(v, 4)) for r, mem in groups[:good]
                for m, v in mem.items()]
        pd.DataFrame(rows).to_csv(self.root / "lumping_groups.csv", index=False)
        sel = "_sel" if cfg.sel_enabled else ""
        dst = Path("mechanisms") / f"{cfg.mech_name}_{cfg.method}{sel}_lumped_{nsp}sp_{cfg.name}.inp"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dst)
        print(f"  Lumped {good} of {len(groups)} groups: {nsp} species, "
              f"{self._count_reactions(f)} reactions")
        print("  Errors: " + ", ".join(f"{k_}={v:.3g}" for k_, v in errs.items()))
        print(f"  Groups and shares: {self.root / 'lumping_groups.csv'}")
        print(f"  Mechanism: {dst}")
        return dst

    # ------------------------------------------------------------- driver
    def finalize(self, removed_sp, removed_rx):
        cfg = self.cfg
        print("\n=== Final mechanism ===")
        ok, errs, tag = self.evaluate(removed_sp, removed_rx, label="final")
        self._write_log()
        n_sp = self.gas.n_species - len(removed_sp)
        src = self.run.mech_path(tag)
        sel = "_sel" if cfg.sel_enabled else ""
        # job name in the file name: two jobs ending with the same size must not overwrite each other
        dst = Path("mechanisms") / f"{cfg.mech_name}_{cfg.method}{sel}_{n_sp}sp_{cfg.name}.inp"
        dst.parent.mkdir(parents=True, exist_ok=True)
        (self.root / "final_mechanism.txt").write_text(f"{dst}\n{src}\n")
        if src.exists():
            shutil.copy(src, dst)
        for ext in (".tran", ".yaml"):          # standalone backend: transport + Cantera copies
            side = src.with_suffix(ext) if ext == ".tran" else self.run.yaml_path(tag)
            if side.exists() and self.run.backend != "optima":
                shutil.copy(side, dst.with_suffix(ext))
        (self.root / "removed_species.txt").write_text("\n".join(sorted(removed_sp)) + "\n")
        (self.root / "removed_reactions.txt").write_text("\n".join(removed_rx) + "\n")
        print(f"  {n_sp} species, {self._count_reactions(src)} reactions (detailed: "
              f"{self.gas.n_species} / {self.gas.n_reactions})")
        print("  Errors: " + ", ".join(f"{k}={v:.3g}" for k, v in errs.items()))
        if cfg.sel_enabled:
            print(f"  Core (fuel sub-mechanism): {len(self.core)} species, all their reactions "
                  f"{'kept' if cfg.sel_protect_reactions else 'subject to pruning'} "
                  f"-> {self.root / 'core_species.txt'}")
        print(f"  Mechanism: {dst}")
        print(f"  Log of all evaluations: {self.root / 'evaluation_log.csv'}")
        print(f"  {'Optima++' if self.run.backend == 'optima' else 'Cantera'} runs in this "
              f"session: {self.count}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="rapod.yaml or legacy jobs.csv")
    ap.add_argument("--resume", action="store_true", help="reuse existing Optima++ results")
    ap.add_argument("--analysis-only", action="store_true",
                    help="only run the reference and write the species scores")
    ap.add_argument("--method", choices=METHODS, help="override the reduction method")
    ap.add_argument("--backend", choices=BACKENDS,
                    help="simulation backend: optima, cantera (standalone) or auto")
    ap.add_argument("--root", help="Optima++ installation / working folder (paths in the config "
                                   "are relative to it); overrides optima_root")
    a = ap.parse_args()

    cfg_path = os.path.abspath(a.config)
    root = a.root
    if root and not os.path.exists(cfg_path):     # config given relative to the root folder
        cfg_path = os.path.join(os.path.abspath(os.path.expanduser(root)), a.config)
    if not root and not cfg_path.lower().endswith(".csv") and yaml is not None:
        with open(cfg_path, encoding="utf-8") as f:
            root = (yaml.safe_load(f) or {}).get("optima_root")
        if root and not os.path.isdir(os.path.expanduser(str(root))):
            # e.g. a job file saved by the GUI on another machine
            print(f"[warning] optima_root {root} not found; working in {os.getcwd()}")
            root = None
    if root:
        root = os.path.abspath(os.path.expanduser(str(root)))
        if not os.path.isdir(root):
            sys.exit(f"Root folder not found: {root}")
        os.chdir(root)
        print(f"Working folder: {root}")
    if a.backend:
        os.environ["RAPOD_BACKEND"] = a.backend
    cfg = load_config(cfg_path)
    if a.method:
        cfg.method = a.method
    print(f"RAPOD4 | job '{cfg.name}' | backend {cfg.backend} | {cfg.mech_file} | solver(s) "
          f"{', '.join(cfg.solvers)} | method {cfg.method} | metric {cfg.error_metric}")
    for t in cfg.targets:
        print(f"  target {t.xml} points {t.points} tolerance {t.tolerance} "
              f"metric {t.metric} solver {t.solver}")
    red = Reducer(cfg, resume=a.resume)
    red.reference()
    red.analyse()
    if a.analysis_only:
        return
    if cfg.sel_enabled:
        core, removed_core = red.core_stage()
        red.rescore_base(core, removed_core)
    best = red.threshold_search()
    if best is None:
        return
    removed = best[1]
    if cfg.sa_enabled:
        removed = red.sensitivity_stage(removed)
    removed_rx = red.reaction_stage(removed) if cfg.rxn_enabled else []
    red.finalize(removed, removed_rx)
    if cfg.lump_enabled:
        red.lumping_stage(removed, removed_rx)


if __name__ == "__main__":
    main()
