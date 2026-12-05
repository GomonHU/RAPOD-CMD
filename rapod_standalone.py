#!/usr/bin/env python3
"""
Standalone simulation backend for RAPOD4 (no Optima++ needed).

`CanteraRunner` has the same interface as `rapod4.OptimaRunner`, so the whole
reduction (reference run, graph analysis, threshold search, sensitivity stage,
reaction pruning, lumping) works unchanged. It

* reads the experimental conditions straight from the ReSpecTh XML files,
* builds every candidate mechanism with Cantera (species and reaction removal
  as Optima++ MECHMOD does: reactions of removed species go, duplicates and
  reverse-written copies of a removed reaction go together),
* simulates the points with Cantera, in parallel (`threads`), and writes
  results and state files in the layout the reducer expects.

Supported experiment types
--------------------------
* ignition delay, shock tube   : constant-volume adiabatic reactor
* ignition delay, RCM          : volume history from the XML (dataPointLink groups),
                                 IDT counted from the end of compression; without a
                                 history: constant volume at the given T, p
* jet-stirred reactor          : isothermal, constant pressure, residence time;
                                 outlet mole fractions of the measured species
* laminar burning velocity     : freely propagating flame (mixture-averaged)

Ignition is detected as in the XML's <ignitionType> (d/dt max, max, baseline
intercepts, concentration thresholds) on p, T or a species (OH* falls back to OH).

The simulations are self-consistent rather than Optima++-identical: the reducer
always compares a candidate with the detailed mechanism simulated the same way,
so the pass/fail decisions do not depend on small differences in the reactor
models. Plug flow reactors and concentration-time profiles are not supported in
standalone mode (use the Optima++ backend for them).
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import cantera as ct

ct.suppress_thermo_warnings()

P_PA = {"pa": 1.0, "kpa": 1e3, "mpa": 1e6, "bar": 1e5, "mbar": 1e2, "atm": 101325.0,
        "torr": 133.322, "psi": 6894.76}
TIME_S = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9, "min": 60.0}
VOL_M3 = {"m3": 1.0, "cm3": 1e-6, "dm3": 1e-3, "l": 1e-3, "ml": 1e-6, "mm3": 1e-9}
INERT = {"N2", "AR", "HE", "NE", "KR", "XE", "CO2", "H2O"}

SUPPORTED = ("idt_st", "idt_rcm", "jsr", "flame")


# =============================================================================
# Experimental conditions from ReSpecTh XML
# =============================================================================
@dataclass
class Point:
    xml_id: str
    point: int
    kind: str                      # idt_st | idt_rcm | jsr | flame | other
    T: float                       # K (RCM: initial, before compression)
    P: float                       # Pa
    X: dict                        # initial / inlet composition (XML species names)
    observables: list              # "IDT" | "LBV" | species names (XML names)
    tres: float | None = None      # s (JSR)
    volume: float | None = None    # m3 (JSR)
    phi: float | None = None
    exp_idt: float | None = None   # s, measured IDT (for the integration window)
    ign_target: str = "p"
    ign_type: str = "d/dt max"
    ign_amount: float | None = None
    vprofile: list | None = None   # [[t (s)], [V (m3)]] (RCM)


def _f(text):
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None


def _temperature(v, unit):
    u = (unit or "K").strip().lower()
    return v + 273.15 if u in ("c", "°c", "degc") else v


def _pressure(v, unit):
    return v * P_PA.get((unit or "Pa").strip().lower(), 1.0)


def _time(v, unit):
    return v * TIME_S.get((unit or "s").strip().lower(), 1.0)


def _volume(v, unit):
    return v * VOL_M3.get((unit or "m3").strip().lower(), 1.0)


def _kind(root) -> str:
    et = (root.findtext("experimentType") or "").lower()
    app = root.find("apparatus")
    ak = ((app.findtext("kind") if app is not None else "") or "").lower()
    if "burning velocity" in et or "flame" in ak:
        return "flame"
    if "ignition" in et:
        return "idt_rcm" if "rapid compression" in ak else "idt_st"
    if "stirred" in ak or "jsr" in ak or "stirred reactor" in et:
        return "jsr"
    return "other"


def read_experiment(path: str, parse_xml) -> list[Point]:
    """All datapoints of a ReSpecTh file. parse_xml: tolerant parser (rapod4.parse_xml)."""
    root = parse_xml(path)
    xml_id = Path(path).stem
    kind = _kind(root)
    common, comp = {}, {}
    cp = root.find("commonProperties")
    if cp is not None:
        for p in cp.findall("property"):
            name = p.get("name")
            if name == "initial composition":
                for c in p.findall("component"):
                    sl = c.find("speciesLink")
                    x = _f(c.findtext("amount"))
                    if sl is not None and x is not None:
                        comp[sl.get("preferredKey")] = x
            elif name != "evaluated standard deviation":
                v = _f(p.findtext("value"))
                if v is not None:
                    common[name] = (v, p.get("units"))
    it = root.find("ignitionType")
    ign = dict(target=(it.get("target") if it is not None else None) or "p",
               type=(it.get("type") if it is not None else None) or "d/dt max",
               amount=_f(it.get("amount")) if it is not None else None)

    # profile groups (RCM volume histories), linked to a datapoint
    profiles = {}
    data_group = None
    for g in root.findall("dataGroup"):
        props = {p.get("id"): (p.get("name"), p.get("units")) for p in g.findall("property")}
        names = {v[0] for v in props.values()}
        if g.get("dataPointLink") or (names <= {"time", "volume", "pressure", "temperature"}
                                      and "time" in names):
            t, V = [], []
            for dp in g.findall("dataPoint"):
                row = {props[c.tag][0]: (_f(c.text), props[c.tag][1]) for c in dp if c.tag in props}
                if "time" in row and "volume" in row and None not in (row["time"][0], row["volume"][0]):
                    t.append(_time(*row["time"]))
                    V.append(_volume(*row["volume"]))
            link = g.get("dataPointLink")
            if t and link:
                for l_ in re.split(r"[,\s]+", link.strip()):
                    if l_.isdigit():
                        profiles[int(l_)] = [t, V]
            continue
        if data_group is None:
            data_group = (g, props)
    if data_group is None:
        return []
    g, props = data_group
    sp_of = {}
    for p in g.findall("property"):
        sl = p.find("speciesLink")
        if sl is not None:
            sp_of[p.get("id")] = sl.get("preferredKey")

    out = []
    for i, dp in enumerate(g.findall("dataPoint"), 1):
        T = _temperature(*common["temperature"]) if "temperature" in common else None
        P = _pressure(*common["pressure"]) if "pressure" in common else None
        tres = _time(*common["residence time"]) if "residence time" in common else None
        vol = _volume(*common["volume"]) if "volume" in common else None
        phi, exp_idt, obs = None, None, []
        X = dict(comp)
        for c in dp:
            if c.tag not in props:
                continue
            name, unit = props[c.tag]
            v = _f(c.text)
            if v is None:
                continue
            if name == "temperature":
                T = _temperature(v, unit)
            elif name == "pressure":
                P = _pressure(v, unit)
            elif name == "residence time":
                tres = _time(v, unit)
            elif name == "volume":
                vol = _volume(v, unit)
            elif name == "equivalence ratio":
                phi = v
            elif name == "ignition delay":
                exp_idt = _time(v, unit)
                obs.append("IDT")
            elif name == "laminar burning velocity":
                obs.append("LBV")
            elif name == "composition" and c.tag in sp_of:
                if kind == "jsr":
                    obs.append(sp_of[c.tag])
        if kind in ("idt_st", "idt_rcm") and "IDT" not in obs:
            obs.append("IDT")
        if kind == "flame" and "LBV" not in obs:
            obs.append("LBV")
        out.append(Point(xml_id=xml_id, point=i, kind=kind, T=T, P=P, X=X,
                         observables=list(dict.fromkeys(obs)), tres=tres, volume=vol, phi=phi,
                         exp_idt=exp_idt, ign_target=ign["target"], ign_type=ign["type"],
                         ign_amount=ign["amount"], vprofile=profiles.get(i)))
    return out


# =============================================================================
# Mechanism handling
# =============================================================================
def _name_map(gas) -> dict:
    return {s.upper(): s for s in gas.species_names}


def map_species(name: str, names: dict) -> str | None:
    """XML species name -> mechanism name (case-insensitive; OH* falls back to OH)."""
    if name is None:
        return None
    u = name.upper()
    if u in names:
        return names[u]
    if u.endswith("*") and u[:-1] in names:
        return names[u[:-1]]
    return None


def _canon(r) -> str:
    def side(d):
        return "+".join(sorted(f"{s}*{n:g}" for s, n in d.items()))
    a, b = side(r.reactants), side(r.products)
    tb = getattr(r, "third_body", None)
    tbn = tb.name if tb is not None else ""
    return "|".join(sorted([a, b])) + "|" + tbn


class MechanismBuilder:
    """Reduced copies of the detailed mechanism, built with Cantera."""

    def __init__(self, yaml_file: str, needs_transport: bool):
        self.yaml_file = str(yaml_file)
        self.gas = ct.Solution(self.yaml_file)
        self.transport = self.gas.transport_model if needs_transport else None
        if needs_transport and self.transport in (None, "", "none", "None"):
            self.transport = "mixture-averaged"
        self.rx_data = [r.input_data for r in self.gas.reactions()]

    def build(self, remove_species=(), remove_groups=(), key_fn=None, group_fn=None):
        """Solution without the given species (and their reactions) and without the
        reactions whose canonical group is in remove_groups."""
        gas = self.gas
        drop = set(remove_species)
        keep_sp = [s for s in gas.species() if s.name not in drop]
        names = {s.name for s in keep_sp}
        groups = set(remove_groups)
        rx = []
        for i, r in enumerate(gas.reactions()):
            if not (set(r.reactants) | set(r.products)) <= names:
                continue
            tb = getattr(r, "third_body", None)
            if tb is not None and tb.name not in ("M", "") and tb.name not in names:
                continue
            if groups and key_fn is not None:
                k = key_fn(r)
                if k is not None and group_fn(k) in groups:
                    continue
            d = dict(self.rx_data[i])
            if isinstance(d.get("efficiencies"), dict):
                d["efficiencies"] = {k: v for k, v in d["efficiencies"].items() if k in names}
            rx.append(d)
        # declared duplicates whose partner is gone
        canon = []
        objs = []
        for d in rx:
            o = ct.Reaction.from_dict(d, gas)
            objs.append(o)
            canon.append(_canon(o))
        cnt = {}
        for c in canon:
            cnt[c] = cnt.get(c, 0) + 1
        for o, c in zip(objs, canon):
            if getattr(o, "duplicate", False) and cnt[c] < 2:
                o.duplicate = False
        kw = dict(thermo="ideal-gas", kinetics="gas", species=keep_sp, reactions=objs)
        if self.transport:
            kw["transport_model"] = self.transport
        return ct.Solution(**kw)


def convert_chemkin(inp: str, tran: str | None, out_yaml: Path, fallback) -> Path:
    """Chemkin -> Cantera YAML. Tries a plain ck2yaml conversion first, then rapod4's
    cantera_fallback (C3Mech blocks, LOWMX/TROEMX simplification)."""
    from cantera import ck2yaml
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    try:
        ck2yaml.convert(str(inp), transport_file=tran, out_name=str(out_yaml), quiet=True,
                        permissive=True)
        ct.Solution(str(out_yaml))
        return out_yaml
    except (Exception, SystemExit) as e:
        print(f"  ck2yaml could not convert {inp} directly ({str(e).strip().splitlines()[-1:]});"
              " trying the simplified conversion")
    return fallback(inp, out_yaml.parent, tran_file=tran)


# =============================================================================
# Simulations (run in worker processes)
# =============================================================================
_GAS_CACHE: dict = {}


def _gas(yaml_file: str):
    g = _GAS_CACHE.get(yaml_file)
    if g is None:
        if len(_GAS_CACHE) > 4:
            _GAS_CACHE.clear()
        g = _GAS_CACHE[yaml_file] = ct.Solution(yaml_file)
    return g


def _mixture(gas, pt: dict) -> dict:
    names = _name_map(gas)
    X, missing = {}, []
    for s, x in pt["X"].items():
        m = map_species(s, names)
        if m is None:
            if x > 1e-6:
                missing.append(s)
            continue
        X[m] = X.get(m, 0.0) + x
    if missing:
        raise ValueError(f"initial species not in the mechanism: {missing}")
    if pt.get("phi") is not None and pt["kind"] == "flame":
        fuel = {s: x for s, x in X.items() if s.upper() not in INERT and s.upper() != "O2"}
        ox = {s: x for s, x in X.items() if s.upper() in INERT or s.upper() == "O2"}
        if fuel and ox:
            gas.TPX = 300.0, ct.one_atm, X
            gas.set_equivalence_ratio(pt["phi"], fuel, ox)
            return dict(zip(gas.species_names, gas.X))
    return X


def _ignition(t, y, kind: str, amount=None) -> float:
    """Ignition time from a time series (t ascending)."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if len(t) < 3:
        return float("nan")
    k = (kind or "d/dt max").strip().lower()
    if k == "max":
        i = int(np.argmax(y))
        return float(t[i]) if 0 < i < len(t) - 1 or y[i] > y[0] else float("nan")
    if k in ("concentration", "relative concentration") and amount is not None:
        thr = amount * (y.max() if k == "relative concentration" else 1.0)
        idx = np.nonzero(y >= thr)[0]
        return float(t[idx[0]]) if len(idx) else float("nan")
    with np.errstate(all="ignore"):
        dy = np.gradient(y, t)
    dy = np.where(np.isfinite(dy), dy, -np.inf)
    i = int(np.argmax(dy))
    if not np.isfinite(dy[i]) or dy[i] <= 0:
        return float("nan")
    if "baseline" in k:
        base = y[0] if "min" not in k else float(np.min(y[: i + 1]))
        return float(t[i] - (y[i] - base) / dy[i])
    return float(t[i])


class _Deadline(Exception):
    pass


def _mk(cls, gas, **kw):
    """Reactor sharing `gas` (clone=False where Cantera knows the argument)."""
    try:
        return cls(gas, clone=False, **kw)
    except TypeError:
        return cls(gas, **kw)


def _ph(r):
    return r.phase if hasattr(type(r), "phase") else r.thermo


def _idt(gas, pt: dict, want_states: bool, deadline: float | None):
    X = _mixture(gas, pt)
    gas.TPX = pt["T"], pt["P"], X
    r = _mk(ct.IdealGasReactor, gas)
    env = _mk(ct.Reservoir, gas)
    net = ct.ReactorNet([r])
    t_eoc = 0.0
    if pt["kind"] == "idt_rcm" and pt.get("vprofile"):
        tp, Vp = (np.asarray(a, float) for a in pt["vprofile"])
        order = np.argsort(tp)
        tp, Vp = tp[order], Vp[order]
        r.volume = float(Vp[0])
        dVdt = np.gradient(Vp, tp) if len(tp) > 1 else np.zeros(1)
        tp_l, dv_l = tp.tolist(), dVdt.tolist()
        w = ct.Wall(r, env, A=1.0)

        def vel(t):
            if t <= tp_l[0] or t >= tp_l[-1]:
                return 0.0
            return float(np.interp(t, tp_l, dv_l))
        w.velocity = vel
        t_eoc = float(tp[int(np.argmin(Vp))])
        net.max_time_step = max(1e-7, float(np.min(np.diff(tp))) if len(tp) > 1 else 1e-4)
    exp = pt.get("exp_idt") or 0.0
    t_end = t_eoc + max(20.0 * exp, 0.05) if exp else t_eoc + 1.0
    target = (pt.get("ign_target") or "p").strip()
    names = _name_map(gas)
    sp = None
    if target.upper() not in ("P", "T"):
        sp = map_species(target, names) or map_species("OH", names)
    ts, ys, rows = [], [], []
    dTmax, ignited = 0.0, False
    lastT, lastt = r.T, 0.0
    Tb, rise = None, None            # temperature at the start of the ignition period, threshold
    while net.time < t_end:
        net.step()
        t = net.time
        ph = _ph(r)
        if target.upper() == "P":
            y = ph.P
        elif target.upper() == "T":
            y = r.T
        else:
            y = ph[sp].X[0] if sp else r.T
        ts.append(t)
        ys.append(y)
        if want_states:
            rows.append((t, r.T, ph.P, ph.X.copy()))
        if Tb is None and t >= t_eoc:
            # ignition = half of the adiabatic (constant-UV) temperature rise from here
            Tb = r.T
            st = ph.state
            try:
                with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                    warnings.simplefilter("ignore")              # solver chatter
                    ph.equilibrate("UV")
                rise = max(30.0, 0.5 * (ph.T - Tb))
            except Exception:
                rise = 200.0
            ph.state = st
        if t > lastt:
            cur = (r.T - lastT) / (t - lastt)
            if Tb is not None:
                dTmax = max(dTmax, cur)
                if r.T > Tb + rise:
                    ignited = True
                if ignited and cur < 1e-3 * dTmax:
                    # past the ignition: a little longer for the derivative, then stop
                    t_end = min(t_end, t + 0.05 * (t - t_eoc) + 1e-6)
            lastT, lastt = r.T, t
        if deadline and time.time() > deadline:
            raise _Deadline()
    ti = np.asarray(ts)
    mask = ti >= t_eoc
    tig = _ignition(ti[mask], np.asarray(ys)[mask], pt.get("ign_type"), pt.get("ign_amount"))
    if not ignited and pt.get("ign_type", "").lower() != "max":
        tig = float("nan")          # no ignition within the window (like WARN_NO_IGN)
    val = tig - t_eoc if np.isfinite(tig) else float("nan")
    return {"IDT": val}, rows


def _jsr(gas, pt: dict, want_states: bool, deadline: float | None):
    X = _mixture(gas, pt)
    tau = pt.get("tres")
    if not tau:
        raise ValueError("JSR point without residence time")
    gas.TPX = pt["T"], pt["P"], X
    inlet = _mk(ct.Reservoir, gas)
    exhaust = _mk(ct.Reservoir, gas)
    r = _mk(ct.IdealGasReactor, gas, energy="off", volume=pt.get("volume") or 1e-4)
    mfc = ct.MassFlowController(inlet, r, mdot=lambda t: r.mass / tau)
    ct.PressureController(r, exhaust, primary=mfc, K=1e-5)
    net = ct.ReactorNet([r])
    rows = []
    grid = np.concatenate([[0.0], np.geomspace(1e-4 * tau, 30.0 * tau, 120)])
    for t in grid[1:]:
        net.advance(t)
        if want_states:
            rows.append((t, r.T, _ph(r).P, _ph(r).X.copy()))
        if deadline and time.time() > deadline:
            raise _Deadline()
    if want_states:
        gas.TPX = pt["T"], pt["P"], X
        rows.insert(0, (0.0, gas.T, gas.P, gas.X.copy()))
    names = _name_map(_ph(r))
    res = {}
    for s in pt["observables"]:
        m = map_species(s, names)
        res[s] = float(_ph(r)[m].X[0]) if m else float("nan")
    return res, rows


def _flame(gas, pt: dict, want_states: bool, deadline: float | None):
    X = _mixture(gas, pt)
    gas.TPX = pt["T"], pt["P"], X
    f = ct.FreeFlame(gas, width=0.03)
    f.set_refine_criteria(ratio=3, slope=0.07, curve=0.14)
    f.transport_model = gas.transport_model if gas.transport_model not in ("", "none", None) \
        else "mixture-averaged"
    f.solve(loglevel=0, auto=True)
    rows = []
    if want_states:
        for j in range(len(f.grid)):
            rows.append((f.grid[j] * 100.0, f.T[j], f.P, f.X[:, j].copy()))
    return {"LBV": float(f.velocity[0]) * 100.0}, rows       # cm/s


def simulate(job: dict) -> dict:
    """Worker: one datapoint. job = dict(yaml, point, states_csv, time_limit)."""
    pt = job["point"]
    t0 = time.time()
    deadline = t0 + job["time_limit"] if job.get("time_limit") else None
    want = bool(job.get("states_csv"))
    out = {"xml_id": pt["xml_id"], "point": pt["point"], "values": {}, "error": None,
           "runtime": 0.0}
    try:
        gas = _gas(job["yaml"])
        if pt["kind"] in ("idt_st", "idt_rcm"):
            vals, rows = _idt(gas, pt, want, deadline)
            coord = "t[s]"
        elif pt["kind"] == "jsr":
            vals, rows = _jsr(gas, pt, want, deadline)
            coord = "t[s]"
        elif pt["kind"] == "flame":
            vals, rows = _flame(gas, pt, want, deadline)
            coord = "x[cm]"
        else:
            raise ValueError(f"experiment type '{pt['kind']}' is not supported by the standalone "
                             "backend")
        out["values"] = vals
        if want and rows:
            arr = np.array([r[3] for r in rows])
            df = pd.DataFrame({coord: [r[0] for r in rows], "T[K]": [r[1] for r in rows],
                               "p[Pa]": [r[2] for r in rows]})
            spc = pd.DataFrame(arr, columns=["x_" + s for s in gas.species_names])
            Path(job["states_csv"]).parent.mkdir(parents=True, exist_ok=True)
            pd.concat([df, spc], axis=1).to_csv(job["states_csv"], index=False)
    except _Deadline:
        out["error"] = "time limit"
    except Exception as e:  # noqa: BLE001 - a failed point is reported, not fatal
        out["error"] = f"{type(e).__name__}: {e}"
    out["runtime"] = time.time() - t0
    return out


# =============================================================================
# Runner with the OptimaRunner interface
# =============================================================================
class CanteraRunner:
    """Standalone backend: Cantera simulations, Cantera-built candidate mechanisms."""

    backend = "cantera"

    def __init__(self, cfg, resume: bool = False, *, parse_xml, fallback, reaction_key,
                 canonical_group, is_flame):
        self.cfg = cfg
        self.resume = resume
        self.auto_timeout = None
        self.last_runtime = 0.0
        self.root = Path(cfg.workdir) / cfg.name
        for d in ("inputs", "mechs", "compiled", "outputs"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self._key_fn, self._group_fn = reaction_key, canonical_group
        self.needs_transport = any(is_flame(t.xml) for t in cfg.targets)
        # experimental conditions
        self.points: dict = {}
        unsupported = []
        for t in cfg.targets:
            pts = {p.point: p for p in read_experiment(t.xml, parse_xml)}
            for n in t.points:
                p = pts.get(n)
                if p is None:
                    sys.exit(f"{t.xml}: datapoint {n} not found")
                if p.kind not in SUPPORTED:
                    unsupported.append(t.xml)
                    break
                self.points[(t.xml_id, n)] = p
        if unsupported:
            sys.exit("The standalone (Cantera) backend cannot simulate these experiment types: "
                     + ", ".join(sorted(set(unsupported)))
                     + ". Use the Optima++ backend for them (backend: optima).")
        # detailed mechanism as Cantera YAML
        self.detailed_yaml = self._detailed_yaml(fallback)
        self.builder = MechanismBuilder(self.detailed_yaml, self.needs_transport)
        print(f"  Standalone backend (Cantera {ct.__version__}): {len(self.points)} simulations "
              f"per run, {int(cfg.threads)} worker(s)")

    # ---------------------------------------------------------- mechanism
    def _detailed_yaml(self, fallback) -> str:
        c = self.cfg
        mf = Path(c.mech_file)
        if mf.suffix.lower() in (".yaml", ".yml"):
            return str(mf)
        side = mf.with_suffix(".yaml")
        if side.exists():
            try:
                g = ct.Solution(str(side))
                if not self.needs_transport or g.transport_model not in ("", "none", "None"):
                    print(f"  Using the Cantera file next to the mechanism: {side}")
                    return str(side)
            except Exception:
                pass
        out = self.root / "compiled" / f"{mf.stem}_detailed.yaml"
        src = [mf, Path(c.tran_file)] if c.tran_file else [mf]
        if out.exists() and all(out.stat().st_mtime >= s.stat().st_mtime for s in src if s.exists()):
            return str(out)
        print(f"  Converting {mf} to Cantera format ...")
        tran = c.tran_file if (c.tran_file and self.needs_transport) else None
        return str(convert_chemkin(str(mf), tran, out, fallback))

    def _mech_yaml(self, mech_file: str) -> str:
        """Cantera file of an explicitly given mechanism (lumping)."""
        mf = Path(mech_file)
        if mf.suffix.lower() in (".yaml", ".yml"):
            return str(mf)
        side = mf.with_suffix(".yaml")          # build_lumped writes one next to the .inp
        if side.exists():
            try:
                g = ct.Solution(str(side))
                if not self.needs_transport or g.transport_model not in ("", "none", "None"):
                    return str(side)
            except Exception:
                pass
        from rapod4 import cantera_fallback
        tran = self.cfg.tran_file if (self.cfg.tran_file and self.needs_transport) else None
        return str(convert_chemkin(str(mf), tran, side, cantera_fallback))

    def yaml_path(self, tag: str) -> Path:
        return self.root / "compiled" / f"{tag}.yaml"

    def mech_path(self, tag: str) -> Path:
        return self.root / "mechs" / f"{tag}.inp"

    def _target_kind(self, t) -> str:
        return "mechtest"

    def prepare_flame_db(self):
        if self.cfg.flame_db:
            print("  [note] flame_database is an Optima++/Zero-RK feature and is ignored by the "
                  "standalone backend")

    def groups(self):
        return [("cantera", "")]

    # ------------------------------------------------------------- inputs
    def write_input(self, tag: str, remove_species=(), remove_reactions=(),
                    save_states=False, need_yaml=False, results_to_xml=False,
                    targets_from_ref=None, mech_file=None) -> Path:
        """Builds the candidate mechanism (YAML + Chemkin copy) and a JSON job file."""
        yml = self.yaml_path(tag)
        inp = self.mech_path(tag)
        if mech_file:
            src = self._mech_yaml(mech_file)
            shutil.copy(src, yml)
            if Path(mech_file).resolve() != inp.resolve():
                shutil.copy(mech_file, inp)
        elif not remove_species and not remove_reactions:
            shutil.copy(self.detailed_yaml, yml)
            if Path(self.cfg.mech_file).suffix.lower() in (".yaml", ".yml"):
                ct.Solution(self.detailed_yaml).write_chemkin(
                    str(inp), overwrite=True, quiet=True)
            else:
                shutil.copy(self.cfg.mech_file, inp)
        elif not (yml.exists() and inp.exists() and self.resume):
            groups = {self._group_fn(k) for k in remove_reactions}
            gas = self.builder.build(remove_species, groups, self._key_fn, self._group_fn)
            gas.write_yaml(str(yml))
            kw = {}
            if self.builder.transport:
                kw["transport_path"] = str(inp.with_suffix(".tran"))
            gas.write_chemkin(str(inp), overwrite=True, quiet=True, **kw)
        jobs = []
        out = self.out_dir(Path(tag))
        for t in self.cfg.targets:
            for n in t.points:
                p = self.points.get((t.xml_id, n))
                if p is None:
                    continue
                jobs.append(dict(yaml=str(yml), point=asdict(p),
                                 states_csv=str(out / "states" / f"states_{t.xml_id}_p{n}.csv")
                                 if save_states else None,
                                 time_limit=self.cfg.job_time_limit))
        path = self.root / "inputs" / f"{tag}.json"
        path.write_text(json.dumps(dict(tag=tag, jobs=jobs), indent=1))
        return path

    # ---------------------------------------------------------------- run
    def out_dir(self, inp: Path) -> Path:
        return self.root / "outputs" / Path(inp).stem

    def run(self, inp: Path, label: str = "") -> Path:
        spec = json.loads(Path(inp).read_text())
        tag = spec["tag"]
        out = self.out_dir(inp)
        res_file = out / "results.csv"
        if self.resume and res_file.exists():
            have = {(k[0], k[1]) for k in self.read_results(out, tag)}
            need = {(j["point"]["xml_id"], j["point"]["point"]) for j in spec["jobs"]}
            states_ok = all(Path(j["states_csv"]).exists() for j in spec["jobs"] if j["states_csv"])
            if need <= have and states_ok:
                print(f"    [resume] using existing results of {tag}")
                return out
        if out.exists():
            shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        limit = self.cfg.timeout or self.auto_timeout
        jobs = spec["jobs"]
        n_proc = max(1, min(int(self.cfg.threads), len(jobs)))
        results, timed_out = [], False
        ctx = mp.get_context("fork" if hasattr(os, "fork") and sys.platform != "darwin"
                             else "spawn")
        pool = ctx.Pool(n_proc)
        try:
            pending = [pool.apply_async(simulate, (j,)) for j in jobs]
            for a in pending:
                rem = None if not limit else max(0.0, limit - (time.time() - t0))
                try:
                    results.append(a.get(timeout=rem))
                except mp.TimeoutError:
                    timed_out = True
                    break
        finally:
            if timed_out:
                pool.terminate()
            else:
                pool.close()
            pool.join()
        self.last_runtime = time.time() - t0
        rows, fails = [], []
        for r in results:
            if r["error"]:
                fails.append(f"{r['xml_id']} p{r['point']}: {r['error']}")
            for obs, v in r["values"].items():
                rows.append(f"{r['xml_id']};{r['point']};{obs};{v!r};{r['runtime']:.3f}")
            if r["error"] and not r["values"]:
                rows.append(f"{r['xml_id']};{r['point']};*;nan;{r['runtime']:.3f}")
        (out / "results.csv").write_text("\n".join(rows) + "\n")
        (out / "runtime.txt").write_text(f"{self.last_runtime:.3f}\n")
        log = self.root / "inputs" / f"{tag}.log"
        log.write_text("\n".join(fails) + ("\n" if fails else ""))
        if timed_out:
            print(f"    Cantera {label or tag}: stopped after {self.last_runtime:.0f} s (time "
                  "limit) -> counted as failed")
            res_file.unlink(missing_ok=True)
            return out
        msg = f"    Cantera {label or tag}: {self.last_runtime:.0f} s"
        if fails:
            msg += f", {len(fails)} failed point(s) (see {log})"
            for f_ in fails[:3]:
                msg += f"\n      {f_}"
        print(msg)
        return out

    # ------------------------------------------------------------ results
    def read_results(self, out: Path, tag: str) -> dict:
        f = Path(out) / "results.csv"
        res = {}
        if not f.exists():
            return res
        for line in f.read_text().splitlines():
            p = line.split(";")
            if len(p) < 4 or p[2] == "*":
                continue
            try:
                v = float(p[3])
            except ValueError:
                v = float("nan")
            res[(p[0], int(p[1]), p[2])] = v
        return res

    def read_errf(self, out: Path) -> dict:
        return {}

    def state_files(self, out: Path) -> dict:
        files = {}
        d = Path(out) / "states"
        if d.is_dir():
            for csv in d.glob("states_*.csv"):
                m = re.match(r"states_(.+)_p(\d+)\.csv$", csv.name)
                if m:
                    files[(m.group(1), int(m.group(2)))] = csv
        return files

    def runtime_estimate(self, out: Path) -> float:
        f = Path(out) / "runtime.txt"
        try:
            return float(f.read_text().strip())
        except (OSError, ValueError):
            return 0.0
