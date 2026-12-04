#!/usr/bin/env python3
"""
flame_grid.py - prepare an Optima++ flame database (seed + synthetic grid) for flame-speed work

Reads laminar burning velocity XML files, finds the range of conditions they cover
(unburned temperature, pressure, equivalence ratio, diluent/O2 ratio) and writes

  1. synthetic RKD xml files (one per temperature/pressure) holding a regular phi grid
     that covers all measurements with a margin, into  xml_flamegrid/<db>/
     These are NOT measurement data: the "burning velocity" values are placeholders
     (Optima++ only simulates points that have a value). They are only used to fill the
     flame database with converged solutions.
  2. an Optima++ input that builds the database:
       MECHMOD (compile for the solver) -> FLAME_DATABASE with CREATE_DATABASE,
       INIT_DATABASE (one easy "seed" flame) and NAME lines for the grid + the real files.
     Optima++ walks from the seed to every point in small T / p / phi steps (continuation)
     and stores each converged flame as a starting guess for the next ones.

Usage (from the Optima++ root folder):
    python3 flame_grid.py --mech mechanisms/NUIG.inp --tran mechanisms/NUIG.tran \
        --db NUIG_nC5OH xml/LFS_*.xml
    bin/Release/OptimaPP flamedb_NUIG_nC5OH.opp

Later runs (MECHTEST, RAPOD4) load the database with
    FLAME_DATABASE ... LOAD_DATABASE <db> ... FORCE_RECALCULATE ... NAME <xml> POINTS ... END
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ATM = 101325.0
P_UNITS = {"atm": ATM, "pa": 1.0, "kpa": 1e3, "bar": 1e5, "mbar": 1e2, "torr": 133.322,
           "mpa": 1e6}
T_UNITS = {"k": (1.0, 0.0), "c": (1.0, 273.15)}


# ----------------------------------------------------------------------------- mechanism
def species_composition(mech: str) -> dict:
    """{SPECIES: {element: count}} from the THERMO block (NASA 7, line 1) of a Chemkin file."""
    comp, inside = {}, False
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
            name = line[:18].split()[0].upper()
            el = {}
            fields = [line[24 + 5 * k: 29 + 5 * k] for k in range(4)] + [line[73:78]]
            for f in fields:
                e, n = f[:2].strip().upper(), f[2:].strip()
                try:
                    if e and e != "0" and float(n) > 0:
                        el[e] = el.get(e, 0) + float(n)
                except ValueError:
                    pass
            comp[name] = el
    return comp


def mech_species(mech: str) -> list[str]:
    """Species of the SPECIES block (the THERMO block may hold unused extra species)."""
    import re
    out, inside = [], False
    for line in Path(mech).read_text(errors="replace").splitlines():
        t = line.split("!")[0].strip()
        if not t:
            continue
        u = t.upper()
        if not inside and re.match(r"^SPEC(IES)?\b", u):
            inside = True
            t = re.sub(r"^\S+", "", t).strip()
            u = t.upper()
        if inside:
            if u.startswith("END") or re.match(r"^(THERMO|REAC)", u):
                break
            toks = t.split()
            if toks and toks[-1].upper() == "END":
                out += toks[:-1]
                break
            out += toks
    return out


def stoich_o2(el: dict) -> float:
    """O2 needed per fuel molecule for complete combustion to CO2 + H2O."""
    return el.get("C", 0) + el.get("H", 0) / 4.0 - el.get("O", 0) / 2.0


# ----------------------------------------------------------------------------- xml reading
def _value(p):
    v = p.findtext("value")
    return float(v) if v is not None and v.strip() else None


def read_lbv(path: str) -> list[dict]:
    """[{T, p, X: {species: x}}] for every datapoint of a laminar burning velocity file."""
    root = ET.parse(path).getroot()
    common_T = common_p = None
    common_X = {}
    for p in root.find("commonProperties").findall("property"):
        name, units = p.get("name", ""), (p.get("units") or "").lower()
        if name == "temperature" and _value(p) is not None:
            f, o = T_UNITS.get(units, (1.0, 0.0))
            common_T = _value(p) * f + o
        elif name == "pressure" and _value(p) is not None:
            common_p = _value(p) * P_UNITS.get(units, 1.0)
        elif p.find("component") is not None:
            for c in p.findall("component"):
                common_X[c.find("speciesLink").get("preferredKey").upper()] = \
                    float(c.findtext("amount"))
    g = root.find("dataGroup")
    cols = {}
    for p in g.findall("property"):
        sl = p.find("speciesLink")
        cols[p.get("id")] = (p.get("name"), sl.get("preferredKey").upper() if sl is not None else None,
                             (p.get("units") or "").lower())
    rows = []
    for dp in g.findall("dataPoint"):
        T, P, X = common_T, common_p, dict(common_X)
        for c in dp:
            if c.tag not in cols or c.text is None or not c.text.strip():
                continue
            name, sp, units = cols[c.tag]
            v = float(c.text)
            if name == "composition" and sp:
                X[sp] = v
            elif name == "temperature":
                f, o = T_UNITS.get(units, (1.0, 0.0))
                T = v * f + o
            elif name == "pressure":
                P = v * P_UNITS.get(units, 1.0)
        rows.append({"T": T, "p": P, "X": X})
    return rows


# ----------------------------------------------------------------------------- grid
def mixture(fuel: str, phi: float, s: float, dil_ratio: float, diluent: str) -> dict:
    """Mole fractions of fuel / O2 / diluent at equivalence ratio phi."""
    o2 = 1.0
    f = phi / s
    d = dil_ratio
    tot = f + o2 + d
    return {fuel: f / tot, "O2": o2 / tot, diluent: d / tot}


SYNTH_XML = """<?xml version="1.0" encoding="utf-8"?>
<experiment>
    <fileAuthor>flame_grid.py - SYNTHETIC GRID, NOT MEASUREMENT DATA</fileAuthor>
    <fileDOI>synthetic-{tag}</fileDOI>
    <fileVersion><major>1</major><minor>0</minor></fileVersion>
    <ReSpecThVersion><major>2</major><minor>3</minor></ReSpecThVersion>
    <bibliographyLink><description>Synthetic conditions for flame database initialization</description></bibliographyLink>
    <experimentType>laminar burning velocity measurement</experimentType>
    <apparatus>
        <kind>flame</kind>
        <mode>premixed</mode>
        <mode>laminar</mode>
    </apparatus>
    <commonProperties>
        <property name="temperature" label="T" sourcetype="reported" units="K"><value>{T:g}</value></property>
        <property name="pressure" label="P" sourcetype="reported" units="Pa"><value>{p:g}</value></property>
        <property name="evaluated standard deviation" sourcetype="calculated" reference="laminar burning velocity" kind="relative" method="generic uncertainty" units="unitless"><value>1.0</value></property>
    </commonProperties>
    <dataGroup id="dg1">
        <property name="composition" id="x1" sourcetype="calculated" units="mole fraction"><speciesLink preferredKey="{fuel}"/></property>
        <property name="composition" id="x2" sourcetype="calculated" units="mole fraction"><speciesLink preferredKey="O2"/></property>
        <property name="composition" id="x3" sourcetype="calculated" units="mole fraction"><speciesLink preferredKey="{diluent}"/></property>
        <property name="laminar burning velocity" id="x4" label="Sl" sourcetype="calculated" units="m/s"/>
{points}
    </dataGroup>
    <comment>Placeholder velocities (0.4 m/s): Optima++ only simulates points that carry a value.
Grid: phi {phi_lo:.2f}-{phi_hi:.2f} step {phi_step:.3f}, diluent/O2 = {dil:.4f}. Do not use as experimental data.</comment>
</experiment>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xml", nargs="+", help="laminar burning velocity xml files (wildcards ok)")
    ap.add_argument("--mech", required=True, help="Chemkin mechanism (with THERMO block)")
    ap.add_argument("--tran", required=True, help="transport file (must cover every species)")
    ap.add_argument("--db", required=True, help="flame database name (ZRKFlameDatabases/<db>)")
    ap.add_argument("--use-name", default=None, help="mechanism USE_NAME (default: db name)")
    ap.add_argument("--solver", default="ZRK", choices=["ZRK", "OS", "cantera"])
    ap.add_argument("--fuel", default=None, help="fuel species (default: largest-C species in the files)")
    ap.add_argument("--phi-step", type=float, default=0.05)
    ap.add_argument("--phi-margin", type=float, default=0.05)
    ap.add_argument("--phi-range", type=float, nargs=2, metavar=("LO", "HI"), default=None,
                    help="explicit grid range (default: data range +/- margin)")
    ap.add_argument("--seed-phi", type=float, default=1.1, help="seed flame phi (fast flames converge best)")
    ap.add_argument("--seed-T", type=float, default=None, help="seed T [K] (default: highest data T)")
    ap.add_argument("--threads", type=int, default=8, help="Optima++ THREAD_LIMIT (flames run 1 core each)")
    ap.add_argument("--time-limit", default="60min", help="TIME_LIMIT per flame job")
    ap.add_argument("--no-real", action="store_true", help="do not add the real xml files to the build")
    a = ap.parse_args()

    files = sorted({f for pat in a.xml for f in glob.glob(pat)})
    if not files:
        sys.exit("No xml files found.")
    comp = species_composition(a.mech)
    # every species needs transport data, or the flame solver stops at once
    have = set()
    for line in Path(a.tran).read_text(errors="replace").splitlines():
        p_ = line.split("!")[0].split()
        if len(p_) >= 7 and p_[1] in ("0", "1", "2"):
            have.add(p_[0].upper())
    miss = [s_ for s_ in mech_species(a.mech) if s_.upper() not in have]
    if miss:
        sys.exit(f"{len(miss)} species of {a.mech} have no transport data in {a.tran}; "
                 f"flames cannot run. Missing: {' '.join(miss)}")
    rows = []
    for f in files:
        for r in read_lbv(f):
            r["file"] = f
            rows.append(r)

    # fuel, diluent, stoichiometry
    species = {s for r in rows for s in r["X"]}
    fuel = (a.fuel or max((s for s in species if s not in ("O2", "N2", "AR", "HE", "CO2", "H2O")),
                          key=lambda s: comp.get(s, {}).get("C", 0) * 100 + comp.get(s, {}).get("H", 0))).upper()
    if fuel not in comp:
        sys.exit(f"Fuel {fuel} not found in the THERMO block of {a.mech}.")
    s = stoich_o2(comp[fuel])
    dils = [d for d in ("N2", "AR", "HE") if any(d in r["X"] for r in rows)]
    if len(dils) != 1:
        sys.exit(f"Expected exactly one diluent in the files, found {dils}. Use files with one bath gas.")
    dil = dils[0]

    phis, ratios = [], []
    for r in rows:
        X = r["X"]
        phis.append(X[fuel] / X["O2"] * s)
        ratios.append(X[dil] / X["O2"])
    ratio = sum(ratios) / len(ratios)
    Ts = sorted({round(r["T"], 1) for r in rows})
    Ps = sorted({round(r["p"], 0) for r in rows})
    if a.phi_range:
        lo, hi = a.phi_range
    else:
        lo = math.floor((min(phis) - a.phi_margin) / a.phi_step + 1e-9) * a.phi_step
        hi = math.ceil((max(phis) + a.phi_margin) / a.phi_step - 1e-9) * a.phi_step
    grid = [round(lo + i * a.phi_step, 4) for i in range(int(round((hi - lo) / a.phi_step)) + 1)]

    print(f"{len(files)} files, {len(rows)} points | fuel {fuel} (O2/fuel = {s:g}) | diluent {dil}, "
          f"{dil}/O2 = {ratio:.4f} (range {min(ratios):.4f}-{max(ratios):.4f})")
    print(f"  T: {Ts} K | p: {[p / ATM for p in Ps]} atm | data phi {min(phis):.3f}-{max(phis):.3f}")
    print(f"  grid phi {grid[0]:.2f}-{grid[-1]:.2f} step {a.phi_step} -> {len(grid)} x {len(Ts)} T x "
          f"{len(Ps)} p = {len(grid) * len(Ts) * len(Ps)} synthetic flames")

    outdir = Path("xml_flamegrid") / a.db
    outdir.mkdir(parents=True, exist_ok=True)
    grid_files = []
    for T in Ts:
        for P in Ps:
            pts = []
            for phi in grid:
                X = mixture(fuel, phi, s, ratio, dil)
                pts.append(f"        <dataPoint><x1>{X[fuel]:.8f}</x1><x2>{X['O2']:.8f}</x2>"
                           f"<x3>{X[dil]:.8f}</x3><x4>0.4</x4></dataPoint>")
            tag = f"{a.db}_T{T:g}_p{P / 1000:g}kPa"
            fn = outdir / f"grid_{tag}.xml"
            fn.write_text(SYNTH_XML.format(tag=tag, T=T, p=P, fuel=fuel, diluent=dil,
                                           points="\n".join(pts), phi_lo=grid[0], phi_hi=grid[-1],
                                           phi_step=a.phi_step, dil=ratio))
            grid_files.append(fn)

    # seed: fast flame (slightly rich, hottest unburned gas) converges most reliably from scratch
    seed_T = a.seed_T or max(Ts)
    seed_p = Ps[len(Ps) // 2]
    seedX = mixture(fuel, a.seed_phi, s, ratio, dil)
    use = a.use_name or a.db
    comp_line = {"ZRK": f"COMPILE_ZRK flamedb/{use}_ZRK", "OS": f"COMPILE_OS flamedb/{use}_OS",
                 "cantera": f"COMPILE_CNT flamedb/{use}.yaml"}[a.solver]
    db_root = {"ZRK": "ZRKFlameDatabases", "OS": "OSFlameDatabases", "cantera": "CNTFlameDatabases"}[a.solver]
    L = ["! Flame database build - generated by flame_grid.py",
         f"! {len(grid) * len(Ts) * len(Ps)} synthetic grid flames"
         + ("" if a.no_real else f" + {len(rows)} measured points") + f", seed phi={a.seed_phi} T={seed_T:g} K",
         "SCRIPT", "  mkdir -p flamedb", f"  rm -rf {db_root}/{a.db}", "END",
         "MECHMOD", f"  USE_NAME  {use}", f"  MECH_FILE {a.mech}", f"  TRAN_FILE {a.tran}",
         f"  {comp_line}", "END",
         "FLAME_DATABASE", f"  MECHANISM {use}", f"  SOLVER {a.solver}"]
    if a.solver == "ZRK":
        L += ["  ZRK_SETTINGS",
              "    TEMPERATURE_SWEEP_STEPS 10        ! steps per 50 K",
              "    PRESSURE_SWEEP_STEPS    10        ! steps per 10 kPa",
              "    PHI_SWEEP_STEPS         5         ! steps per 0.1 phi",
              "    NPROCS_UNSTEADY         1         ! portable serial Zero-RK build",
              "    NPROCS_STEADY           1",
              "    MIN_PTS_PER_LF          12",
              "    SWITCH_TO_UNSTEADY      on        ! retry with the unsteady solver if steady fails",
              "  END"]
    L += [f"  THREAD_LIMIT {a.threads}", f"  TIME_LIMIT {a.time_limit}",
          "  RETRY_COUNT 2", f"  CREATE_DATABASE {a.db}"]
    if a.solver == "ZRK":
        L += ["  INIT_DATABASE", "    INLET", f"      TEMPERATURE {seed_T:g}", f"      PRESSURE    {seed_p:g}",
              "      COMPOSITION"] + [f"        {k} {v:.8f}" for k, v in seedX.items()] + \
             ["      END", "    END", "  END"]
    L += [f"  NAME {f} POINTS all" for f in grid_files]
    if not a.no_real:
        L += [f"  NAME {f} POINTS all" for f in files]
    L += ["END", ""]
    inp = Path(f"flamedb_{a.db}.opp")
    inp.write_text("\n".join(L))
    print(f"  wrote {len(grid_files)} grid files to {outdir}/ and the build input {inp}")
    print(f"  run:  {os.path.join('bin', 'Release', 'OptimaPP')} {inp}")


if __name__ == "__main__":
    main()
