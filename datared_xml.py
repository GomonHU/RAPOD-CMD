#!/usr/bin/env python3
"""
datared_xml.py - Datared point selection straight from ReSpecTh/RKD XML files.

Reads the experiment files, builds the Datared point table itself (one row per datapoint:
conditions, experiment kind, measured value, optional Optima++ errors) and selects
representative points with the Datared engine (datared_core.py). No hand-made CSV needed.

Modes
  medoids   plain medoids: k points covering the condition space. For RAPOD4 targets,
            quick MECHTEST screening, sensitivity runs. Weights are not meaningful here.
  weighted  Datared selection + weights that reproduce the full error function. For
            Optima++ optimization; needs --results (errors of a starting mechanism).

Features (columns of the point table)
  T     temperature [K] (RCM: end-of-compression Tc if --mech is given, else initial T)
  p     pressure [bar] (RCM: pc with --mech)
  phi   equivalence ratio from the initial composition (InChI formulas, else the mechanism)
  xfuel fuel mole fraction      dil  diluent fraction (N2, Ar, He, CO2, H2O)
  tres  residence time [s] (JSR/PFR)          Exp  measured value (IDT [ms], LBV ...)
  Kind  experiment kind (idt_st, idt_rcm, jsr, pfr, flame, ...)  - discrete
  Xmlid file name - discrete; Sim, ErrF from --results

Examples
  # 40 points covering everything in xml/, as a RAPOD4 targets block
  python datared_xml.py xml/*.xml --k 40 --rapod rapod_targets.yaml
  # same, RCM at compression conditions, also export the table for Datared_gui
  python datared_xml.py xml/HPST*.xml xml/RCM*.xml xml/JSR*.xml --mech mechanisms/M.inp \\
         --k 30 --csv datared_points.csv --rapod targets.yaml
  # weighted selection for an optimization, errors from a MECHTEST run
  python datared_xml.py xml/*.xml --mode weighted --k 50 \\
         --results outputs/val.opp/ZRK/mechTestResults_v_det.csv --optima weights.txt
  # how good is each k?
  python datared_xml.py xml/*.xml --scan 10:60:5
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import datared_core as dc  # noqa: E402
import rapod4  # noqa: E402  (tolerant XML parser, datapoint counting, cantera_fallback)

P_BAR = {"atm": 1.01325, "bar": 1.0, "pa": 1e-5, "kpa": 1e-2, "mpa": 10.0, "torr": 1.33322e-3,
         "mbar": 1e-3, "psi": 0.0689476}
T_UNIT = {"k": lambda v: v, "c": lambda v: v + 273.15, "°c": lambda v: v + 273.15}
TIME_S = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9, "min": 60.0}
INERT = {"N2", "AR", "HE", "CO2", "H2O", "NE", "KR", "XE"}
DEFAULT_FEATURES = "T:rec,p:log,phi:log"


# --------------------------------------------------------------------------- composition
def formula_from_inchi(inchi: str | None) -> dict:
    if not inchi:
        return {}
    parts = inchi.split("/")
    return parse_formula(parts[1]) if len(parts) > 1 else {}


def parse_formula(f: str) -> dict:
    out = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        out[el.upper()] = out.get(el.upper(), 0) + (int(n) if n else 1)
    return out


def formula_from_name(name: str) -> dict:
    """Best guess from a Chemkin-like name: NC5H11OH -> C5H12O, IC4H9OH ..."""
    n = name.upper()
    if n in ("AR", "HE", "NE", "KR", "XE"):
        return {n: 1}
    n = re.sub(r"^[NIST]-?(?=C\d)", "", n)          # isomer prefixes
    n = re.sub(r"^[A-Z]{1,3}-(?=C)", "", n)
    if not re.fullmatch(r"([CHON]\d*)+", n):
        return {}
    return parse_formula(n)


class Composer:
    """Element counts of species: InChI in the file > mechanism (Cantera) > name."""

    def __init__(self, mech: str | None):
        self.mech, self.gas, self.cache = mech, None, {}

    def solution(self):
        if self.gas is None and self.mech and not getattr(self, "failed", False):
            try:
                import cantera as ct
                yml = Path(self.mech)
                if yml.suffix not in (".yaml", ".yml"):
                    side = yml.with_suffix(".yaml")          # converted file next to the .inp
                    yml = side if side.exists() else rapod4.cantera_fallback(
                        str(yml), Path("rapod") / "_datared")
                self.gas = ct.Solution(str(yml))
            except (Exception, SystemExit) as e:
                self.failed = True
                print(f"  [warning] mechanism could not be loaded ({str(e)[:80]}): "
                      "RCM initial conditions and file compositions are used", file=sys.stderr)
        return self.gas

    def elements(self, name: str, inchi: str | None) -> dict:
        key = name.upper()
        if key in self.cache:
            return self.cache[key]
        e = formula_from_inchi(inchi)
        if not e and self.mech:
            g = self.solution()
            names = {s.upper(): s for s in g.species_names}
            if key in names:
                e = {k.upper(): int(round(v)) for k, v in g.species(names[key]).composition.items()}
        if not e:
            e = formula_from_name(name)
        self.cache[key] = e
        return e


def mixture_features(comp: list, composer: Composer) -> dict:
    """phi, fuel and diluent mole fractions from [(name, inchi, x)]."""
    o2_need = o2 = xfuel = dil = 0.0
    for name, inchi, x in comp:
        u = name.upper()
        if u == "O2":
            o2 += x
            continue
        if u in INERT:
            dil += x
            continue
        e = composer.elements(name, inchi)
        if not e:
            print(f"  [warning] unknown composition of {name}: counted as fuel-free", file=sys.stderr)
            continue
        need = e.get("C", 0) + e.get("H", 0) / 4.0 - e.get("O", 0) / 2.0
        if need > 0 and u not in ("CO",):
            o2_need += x * need
            xfuel += x
    phi = o2_need / o2 if o2 > 0 else float("nan")
    return {"phi": phi, "xfuel": xfuel, "dil": dil}


# --------------------------------------------------------------------------- xml reading
def _f(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def experiment_kind(root) -> str:
    et = (root.findtext("experimentType") or "").lower()
    app = root.find("apparatus")
    kind = ((app.findtext("kind") if app is not None else "") or "").lower()
    if "burning velocity" in et or "flame" in kind:
        return "flame"
    if "ignition" in et:
        if "rapid compression" in kind:
            return "idt_rcm"
        return "idt_st" if "shock" in kind else "idt"
    if "stirred" in kind or "jsr" in kind:
        return "jsr"
    if "flow reactor" in kind or "plug" in kind:
        return "pfr"
    if "shock" in kind:
        return "st_profile"
    return re.sub(r"\W+", "_", et.strip())[:20] or "other"


def common_props(root):
    out, comp = {}, []
    cp = root.find("commonProperties")
    if cp is None:
        return out, comp
    for p in cp.findall("property"):
        name = p.get("name")
        if name == "initial composition":
            for c in p.findall("component"):
                sl = c.find("speciesLink")
                x = _f(c.findtext("amount"))
                if sl is not None and x is not None:
                    comp.append((sl.get("preferredKey"), sl.get("InChI"), x))
        else:
            v = _f(p.findtext("value"))
            if v is not None:
                out[name] = (v, (p.get("units") or "").strip())
    return out, comp


def first_group(root):
    """(dataGroup, {id: (name, units, species)}, rows) of the experimental datapoints."""
    for g in root.findall("dataGroup"):
        props = {}
        for p in g.findall("property"):
            sl = p.find("speciesLink")
            props[p.get("id")] = (p.get("name"), (p.get("units") or "").strip(),
                                  sl.get("preferredKey") if sl is not None else None)
        names = {v[0] for v in props.values()}
        if not names or (names <= {"time", "volume", "pressure", "temperature"} and "time" in names):
            continue
        rows = []
        for dp in g.findall("dataPoint"):
            r = []
            for c in dp:
                if c.tag in props:
                    r.append((*props[c.tag], _f(c.text), c.text))
            rows.append(r)
        return g, props, rows
    return None, {}, []


def rcm_compression(root, rows_T_p, comp, composer):
    """End-of-compression Tc [K], pc [bar] per datapoint (isentropic, mechanism thermo)."""
    gas = composer.solution()
    if gas is None:
        return {}
    names = {s.upper(): s for s in gas.species_names}
    X = {names[n.upper()]: x for n, _, x in comp if n.upper() in names}
    hist = {}
    for g in root.findall("dataGroup"):
        link = g.get("dataPointLink")
        if not link:
            continue
        ids = {p.get("id"): p.get("name") for p in g.findall("property")}
        V = [_f(c.text) for dp in g.findall("dataPoint") for c in dp if ids.get(c.tag) == "volume"]
        V = [v for v in V if v is not None]
        if V:
            hist[int(link)] = (V[0], min(V))
    out = {}
    for i, (T, p_bar) in rows_T_p.items():
        if i not in hist or T is None or p_bar is None:
            continue
        gas.TPX = T, p_bar * 1e5, X
        s, v = gas.SV
        gas.SV = s, v * hist[i][1] / hist[i][0]
        out[i] = (gas.T, gas.P / 1e5)
    return out


def read_xml(path: Path, composer: Composer, rel_to: Path) -> list[dict]:
    root = rapod4.parse_xml(str(path))
    kind = experiment_kind(root)
    common, comp = common_props(root)
    mix = mixture_features(comp, composer) if comp else {}
    g, props, rows = first_group(root)
    if g is None:
        print(f"  {path.name}: no datapoints - skipped", file=sys.stderr)
        return []

    def conv(name, v, unit):
        if v is None:
            return None
        u = unit.lower()
        if name == "temperature":
            return T_UNIT.get(u, lambda x: x)(v)
        if name == "pressure":
            return v * P_BAR.get(u, 1.0)
        if name in ("ignition delay", "residence time", "time"):
            return v * TIME_S.get(u, 1e-3) * (1e3 if name == "ignition delay" else 1.0)  # IDT in ms
        return v

    cT = conv("temperature", *common["temperature"]) if "temperature" in common else None
    cp = conv("pressure", *common["pressure"]) if "pressure" in common else None
    ctr = conv("residence time", *common["residence time"]) if "residence time" in common else None

    try:
        rel = path.resolve().relative_to(rel_to.resolve())
    except ValueError:
        rel = path
    folder = rel.parent.as_posix()
    out, Tp = [], {}
    for i, r in enumerate(rows, 1):
        rec = {"Type": kind, "Path": (folder + "/") if folder not in ("", ".") else "",
               "Xmlid": path.stem, "Point": i, "Kind": kind,
               "T": cT, "p": cp, "tres": ctr, **mix, "Exp": None, "nobs": 0}
        for name, unit, sp, v, raw in r:
            if v is None:
                print(f"  [warning] {path.name} point {i}: unreadable {name} {raw!r}", file=sys.stderr)
                continue
            if name == "temperature":
                rec["T"] = conv(name, v, unit)
            elif name == "pressure":
                rec["p"] = conv(name, v, unit)
            elif name == "residence time":
                rec["tres"] = conv(name, v, unit)
            elif name == "equivalence ratio":
                rec["phi"] = v
            elif name in ("ignition delay", "laminar burning velocity"):
                rec["Exp"] = conv(name, v, unit)
                rec["nobs"] += 1
            elif name == "composition":
                rec["nobs"] += 1
        Tp[i] = (rec["T"], rec["p"])
        out.append(rec)

    if kind == "idt_rcm":
        cmp = rcm_compression(root, Tp, comp, composer) if composer.mech else {}
        if not cmp:
            print(f"  {path.name}: RCM without --mech (or no volume histories): initial T, p used",
                  file=sys.stderr)
        for rec in out:
            if rec["Point"] in cmp:
                rec["T0"], rec["p0"] = rec["T"], rec["p"]
                rec["T"], rec["p"] = cmp[rec["Point"]]
    return out


# --------------------------------------------------------------------------- Optima results
def read_results(files: list[str]) -> dict:
    """{(xml stem, point): (sum ln^2(sim/exp), n, sim of the last scalar)} from mechTestResults*.csv."""
    acc = defaultdict(lambda: [0.0, 0, None, None])
    for f in files:
        for row in csv.reader(open(f, errors="replace"), delimiter=";"):
            if len(row) < 5 or not row[0].lower().endswith(".xml"):
                continue
            try:
                pt, e, s = int(row[1]), float(row[3]), float(row[4])
            except ValueError:
                continue
            if e <= 0 or s <= 0 or any(x.startswith("WARN_NO_IGN") for x in row[5:]):
                continue
            a = acc[(Path(row[0]).stem, pt)]
            a[0] += math.log(s / e) ** 2
            a[1] += 1
            a[2], a[3] = s, e
    return acc


# --------------------------------------------------------------------------- selection
def parse_features(text: str, df: pd.DataFrame):
    mapped, ptypes = [], {}
    for tok in [t for t in re.split(r"[,\s]+", text) if t]:
        name, _, scale = tok.partition(":")
        if name not in df.columns:
            sys.exit(f"Unknown feature '{name}'. Available: {', '.join(feature_columns(df))}")
        col = pd.to_numeric(df[name], errors="coerce")
        if col.notna().sum() == 0:
            print(f"  [note] feature {name} is empty for these files - ignored", file=sys.stderr)
            continue
        scale = scale or "lin"
        if scale in ("log", "rec") and (col.dropna() <= 0).any():
            print(f"  [note] {name} has values <= 0: {scale} -> lin", file=sys.stderr)
            scale = "lin"
        mapped.append(name)
        ptypes[name] = scale
    return mapped, ptypes


def feature_columns(df):
    return [c for c in ("T", "p", "phi", "xfuel", "dil", "tres", "Exp", "Sim", "ErrF", "T0", "p0")
            if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().any()]


def prepare(df: pd.DataFrame, mapped: list):
    """Missing feature values: per-kind median, then overall median (keeps the row usable)."""
    d = df.copy()
    for c in mapped:
        d[c] = pd.to_numeric(d[c], errors="coerce")
        d[c] = d[c].fillna(d.groupby("Kind")[c].transform("median")).fillna(d[c].median())
    return d


def select(df, mapped, ptypes, discrete, k, mode, engine, onehot, stratified, sorter, sortrule):
    plog = {p: "abs" for p in mapped}
    res = dc.run_discretization_core(
        mapped, discrete, ptypes, {p: 3 for p in mapped}, plog, "Weight", df, discrete + mapped,
        sorter, sortrule, 0, seg_strategy="K-Medoids Proximity", kmedoids_k=int(k),
        plain_medoids=(mode == "medoids"), fitness_method="Energy Distance Decay",
        stratified_kmedoids=stratified, kmedoids_engine=engine, onehot_distance=onehot)
    keys = ("dp", "dw", "dx", "sel", "sigmaset", "nameset", "xml", "point", "weight", "Emax", "H",
            "keff", "util", "rmsd", "rrmse", "energy", "score")
    return dict(zip(keys, res))


# --------------------------------------------------------------------------- outputs
METRIC = {"jsr": ("log", 0.15), "pfr": ("log", 0.15)}


def _ranges(pts):
    pts, out, i = sorted(set(pts)), [], 0
    while i < len(pts):
        j = i
        while j + 1 < len(pts) and pts[j + 1] == pts[j] + 1:
            j += 1
        out.append(str(pts[i]) if j - i < 2 else f"{pts[i]}-{pts[j]}")
        if j - i == 1:
            out[-1] = f"{pts[i]},{pts[j]}"
        i = j + 1
    return ",".join(out)


def rapod_block(sel: pd.DataFrame, kinds: dict) -> str:
    lines = ["# generated by datared_xml.py - paste under 'targets:' of a RAPOD4 job",
             "targets:"]
    for (path, x), g in sel.groupby(["Path", "Xmlid"], sort=True):
        name = f"{path}{x}" if path and path != "xml/" else x
        kind = kinds.get(x, "")
        m, tol = METRIC.get(kind, ("relative", 0.1))
        extra = ", solver: OS" if kind == "idt_rcm" else ""
        lines.append(f"  - {{xml: {name}, points: \"{_ranges(g['Point'].astype(int))}\", "
                     f"metric: {m}, tolerance: {tol}{extra}}}   # {kind}, {len(g)} pt")
    return "\n".join(lines) + "\n"


def optima_block(r: dict, df: pd.DataFrame, weighted: bool) -> str:
    lines = []
    if weighted:
        lines += ["!----------------------------------------------", "!GENERATED WEIGHT BLOCK:",
                  "POINT_WEIGHTS", *r["sigmaset"], "END"]
    lines += ["!----------------------------------------------", "!GENERATED NAME BLOCK:", *r["nameset"],
              "!----------------------------------------------", "!GENERATED VALIDATION BLOCK:",
              "VALIDATE", "VALIDATE_INIT_SET on", "VALIDATE_ON_IMPROVEMENT"]
    lines += sorted(set("NAME " + df["Path"].astype(str) + df["Xmlid"].astype(str) + ".xml POINTS "
                        + df["Point"].astype(str) + " WEIGHT 1.0"))
    lines += ["END", "END", "!----------------------------------------------"]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- main
def build_table(files, mech, results, force, rel_to):
    composer = Composer(mech)
    rows = []
    for f in files:
        rows += read_xml(Path(f), composer, rel_to)
    if not rows:
        sys.exit("No datapoints found.")
    df = pd.DataFrame(rows)
    df["ExE"], df["Force"], df["ErrF"] = 1.0, 0, 1.0
    if results:
        res = read_results(results)
        hit = 0
        for i, r in df.iterrows():
            a = res.get((r["Xmlid"], int(r["Point"])))
            if a and a[1]:
                df.at[i, "ErrF"] = a[0] / a[1]
                hit += 1
                if r["nobs"] == 1 and a[2] is not None:
                    df.at[i, "Sim"] = a[2]
        print(f"  errors from {len(results)} result file(s): {hit}/{len(df)} points matched",
              file=sys.stderr)
        if hit == 0:
            print("  [warning] no point matched the results: check that they are from the same xml files",
                  file=sys.stderr)
    for spec in force or []:
        x, _, pts = spec.partition(":")
        sel = df["Xmlid"] == Path(x).stem
        if pts:
            sel &= df["Point"].isin(rapod4._parse_points(pts))
        df.loc[sel, "Force"] = 1
    return dc.normalize_ids(df)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xmls", nargs="+", help="experiment files (globs are expanded by the shell)")
    ap.add_argument("--k", type=int, default=30, help="number of clusters / representative points")
    ap.add_argument("--mode", choices=["medoids", "weighted"], default="medoids")
    ap.add_argument("--features", default=DEFAULT_FEATURES,
                    help=f"continuous features with scale lin|rec|log (default {DEFAULT_FEATURES})")
    ap.add_argument("--discrete", default="Kind", help="discrete columns, e.g. Kind or Kind,Xmlid ('' = none)")
    ap.add_argument("--onehot", type=float, default=0.7,
                    help="distance of a discrete mismatch (continuous features span 0-1; default 0.7)")
    ap.add_argument("--stratified", action="store_true", help="cluster each discrete group separately")
    ap.add_argument("--engine", choices=["pam", "kmeans"], default="pam",
                    help="pam = true k-medoids (FasterPAM), kmeans = KMeans + nearest point")
    ap.add_argument("--mech", help="mechanism: RCM end-of-compression T,p and unknown species compositions")
    ap.add_argument("--results", nargs="*", default=[],
                    help="Optima++ mechTestResults*.csv: per-point errors (ErrF) and Sim")
    ap.add_argument("--sorter", default="ErrF", help="weighted mode: selection parameter (default ErrF)")
    ap.add_argument("--rule", default="median", choices=["median", "max", "min", "mean", "middle", "all_three"])
    ap.add_argument("--force", nargs="*", help="always keep: XML or XML:points, e.g. HPST_phi10p15:1,8")
    ap.add_argument("--root", default=".", help="Optima++ root; paths in the output are relative to it")
    ap.add_argument("--csv", help="write the point table (Datared_gui-compatible, ';')")
    ap.add_argument("--rapod", help="write a RAPOD4 targets block")
    ap.add_argument("--optima", help="write an Optima++ NAME (+ POINT_WEIGHTS) + VALIDATE block")
    ap.add_argument("--scan", help="kmin:kmax[:step] - score table over k instead of one selection")
    a = ap.parse_args()

    df = build_table(a.xmls, a.mech, a.results, a.force, Path(a.root))
    kinds = dict(zip(df["Xmlid"], df["Kind"]))
    print(f"  {len(df)} datapoints in {df['Xmlid'].nunique()} files: "
          + ", ".join(f"{k} {n}" for k, n in df["Kind"].value_counts().items()), file=sys.stderr)
    if a.csv:
        df.drop(columns=["ID"]).to_csv(a.csv, sep=";", index=False)
        print(f"  point table -> {a.csv}", file=sys.stderr)

    mapped, ptypes = parse_features(a.features, df)
    discrete = [c for c in re.split(r"[,\s]+", a.discrete) if c]
    for c in discrete:
        if c not in df.columns:
            sys.exit(f"Unknown discrete column '{c}'.")
    if a.mode == "weighted" and not a.results:
        print("  [warning] weighted mode without --results: all ErrF = 1, weights only reflect counts",
              file=sys.stderr)
    work = prepare(df, mapped)
    engine = dc.ENGINE_PAM if a.engine == "pam" else dc.ENGINE_KMEANS

    if a.scan:
        parts = [int(x) for x in a.scan.split(":")]
        ks = range(parts[0], parts[1] + 1, parts[2] if len(parts) > 2 else 1)
        print(f"{'k':>4} {'points':>7} {'energy':>8} {'hull %':>7} {'EW-RMSD':>8} {'R-RMSE':>7}")
        for k in ks:
            if k > len(work):
                break
            r = select(work, mapped, ptypes, discrete, k, a.mode, engine, a.onehot, a.stratified,
                       a.sorter, a.rule)
            print(f"{k:4d} {len(r['sel']):7d} {r['energy']:8.4f} {(1 - r['Emax']) * 100:7.1f} "
                  f"{r['rmsd']:8.4f} {r['rrmse']:7.3f}")
        print("(energy: exp(-energy distance), 1 = same distribution; hull: condition-space volume kept)")
        return

    r = select(work, mapped, ptypes, discrete, min(a.k, len(work)), a.mode, engine, a.onehot,
               a.stratified, a.sorter, a.rule)
    sel = r["sel"].merge(df[["ID", "T", "p", "phi"]], on="ID", how="left")
    print(f"selected {len(sel)} of {len(df)} points  |  energy fitness {r['energy']:.4f}  |  "
          f"hull kept {(1 - r['Emax']) * 100:.1f}%  |  EW-RMSD {r['rmsd']:.4f}")
    for (x, kind), g in sel.groupby(["Xmlid", "Type"]):
        print(f"  {x:22s} {kind:8s} points {_ranges(g['Point'].astype(int))}")
    missing = sorted(set(df["Xmlid"]) - set(sel["Xmlid"]))
    if missing:
        print(f"  files without a selected point: {', '.join(missing)}")
    if a.rapod:
        Path(a.rapod).write_text(rapod_block(sel, kinds))
        print(f"  RAPOD4 targets -> {a.rapod}", file=sys.stderr)
    if a.optima:
        Path(a.optima).write_text(optima_block(r, df, a.mode == "weighted"))
        print(f"  Optima++ block -> {a.optima}", file=sys.stderr)


if __name__ == "__main__":
    main()
