#!/usr/bin/env python3
"""
estimate_transport.py - complete a Chemkin transport file for species that have no entry

For every species of the mechanism that is missing from the transport file, the
Lennard-Jones parameters are estimated from SIMILAR species that do have data:

  tier 1 "isomers"      reference species with the same formula (CxHyOz): median of their
                        parameters
  tier 2 "same C,O"     same numbers of C and O atoms, H within +/-3 (radicals, more/less
                        saturated analogues): median
  tier 3 "interpolated" same O count (or +/-1) and C within +/-2: weighted linear fit of
                        sigma, epsilon/k and polarizability against molecular weight,
                        evaluated at the species' molecular weight; dipole moment and
                        rotational relaxation number: weighted median
Geometry: 0 for atoms, 1 for linear molecules found among the references (majority), else 2.

Reference compositions come from the THERMO block of the mechanism and from any extra
thermo files given (--therm), so all species of a large transport file can be used.

Every estimated line is marked with a comment naming the method and the reference species,
and a CSV report is written. --validate runs a leave-one-out test on species that HAVE data
(estimate each one with its own entry removed) and reports the errors of sigma, epsilon/k
and of the binary diffusion coefficient with N2 at 1000 K and 1 atm.

    python3 estimate_transport.py --mech mechanisms/C3Mech401_nC5OH_s718_A.inp \\
        --tran mechanisms/C3MechV4.0.1.TRAN --therm mechanisms/C3MechV4.0.1.THERM \\
        --out mechanisms/C3Mech401_nC5OH_s718_A_estimated.TRAN --validate
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np

AW = {"H": 1.00794, "C": 12.0107, "O": 15.9994, "N": 14.0067, "AR": 39.948, "HE": 4.002602}


# ----------------------------------------------------------------------------- reading
def thermo_composition(path: str) -> dict:
    """{SPECIES: {element: count}} from NASA-7 entries (works for .inp THERMO blocks and
    stand-alone thermo files)."""
    comp = {}
    lines = Path(path).read_text(errors="replace").splitlines()
    # mechanism files: only the THERMO block (reaction lines can also have a '1' in column 80)
    starts = [i for i, l in enumerate(lines) if l[:6].upper().startswith("THER")]
    if starts:
        sub = []
        for l in lines[starts[0] + 1:]:
            u = l[:6].upper()
            if u.startswith("END") or u.startswith("REAC"):
                break
            sub.append(l)
        lines = sub
    for line in lines:
        if len(line) >= 80 and line[79] == "1" and line[:18].split():
            el = {}
            for f in [line[24 + 5 * k: 29 + 5 * k] for k in range(4)] + [line[73:78]]:
                e, n = f[:2].strip().upper(), f[2:].strip()
                try:
                    if e and e != "0" and float(n) > 0:
                        el[e] = el.get(e, 0) + float(n)
                except ValueError:
                    pass
            if el:
                comp.setdefault(line[:18].split()[0].upper(), el)
    return comp


def mech_species(mech: str) -> list[str]:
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


def read_tran(path: str) -> dict:
    """{NAME: (geom, eps_k, sigma, dipole, polar, zrot)}"""
    out = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        p = line.split("!")[0].split()
        if len(p) >= 7 and p[1] in ("0", "1", "2"):
            try:
                out.setdefault(p[0].upper(), (int(p[1]), *map(float, p[2:7])))
            except ValueError:
                pass
    return out


def mw(el: dict) -> float:
    return sum(AW.get(e, 0.0) * n for e, n in el.items())


# ----------------------------------------------------------------------------- estimation
def _wmedian(v, w):
    o = np.argsort(v)
    v, w = np.asarray(v)[o], np.asarray(w)[o]
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, 0.5 * c[-1])])


def estimate(name: str, el: dict, refs: dict, comps: dict):
    """(geom, eps, sig, dip, pol, zrot, method, reference names)"""
    C, H, O = (int(round(el.get(k, 0))) for k in ("C", "H", "O"))
    W = mw(el)
    heavy = C + O + int(round(el.get("N", 0)))
    if heavy <= 1 and H <= 1:
        return None
    cand = []
    for r, par in refs.items():
        e = comps.get(r)
        if e is None or r == name.upper() or any(k not in ("C", "H", "O") for k in e):
            continue
        cand.append((r, int(round(e.get("C", 0))), int(round(e.get("H", 0))),
                     int(round(e.get("O", 0))), mw(e), par))

    def geom(sel):
        g = [p[0] for *_, p in sel]
        return 1 if g.count(1) > len(g) / 2 else 2

    # tier 1: isomers
    t1 = [c for c in cand if (c[1], c[2], c[3]) == (C, H, O)]
    if t1:
        P = np.array([c[5][1:] for c in t1])
        med = np.median(P, axis=0)
        return (geom(t1), *med, "isomers", [c[0] for c in t1])
    # tier 2: same C and O, similar H
    t2 = [c for c in cand if c[1] == C and c[3] == O and abs(c[2] - H) <= 3]
    if t2:
        P = np.array([c[5][1:] for c in t2])
        w = np.array([1.0 / (1 + abs(c[2] - H)) for c in t2])
        est = [_wmedian(P[:, k], w) for k in range(5)]
        return (geom(t2), *est, "same C,O", [c[0] for c in t2])
    # tier 3: interpolate in molecular weight among related species
    for dO in (0, 1):
        t3 = [c for c in cand if abs(c[3] - O) <= dO and abs(c[1] - C) <= 2 and c[1] > 0]
        if len({round(c[4]) for c in t3}) >= 3:
            break
    if not t3:
        return None
    Ws = np.array([c[4] for c in t3])
    P = np.array([c[5][1:] for c in t3])
    w = np.array([1.0 / (1 + abs(c[1] - C) + 2 * abs(c[3] - O)) for c in t3])
    est = []
    for k in range(5):
        y = P[:, k]
        if k in (0, 1, 3) and len(set(np.round(Ws))) >= 2:      # eps, sigma, polarizability
            A = np.vstack([Ws, np.ones_like(Ws)]).T * np.sqrt(w)[:, None]
            coef, *_ = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)
            v = coef[0] * W + coef[1]
            lo, hi = y.min(), y.max()
            span = hi - lo
            v = float(np.clip(v, lo - 0.25 * span, hi + 0.25 * span))   # no wild extrapolation
        else:                                                    # dipole, Zrot
            v = _wmedian(y, w)
        est.append(max(v, 0.0))
    return (geom(t3), *est, "interpolated", [c[0] for c in t3])


# ----------------------------------------------------------------------------- diffusion
def omega11(Ts):
    """Collision integral Omega(1,1)* (Neufeld et al. 1972)."""
    return (1.06036 / Ts ** 0.15610 + 0.19300 / math.exp(0.47635 * Ts)
            + 1.03587 / math.exp(1.52996 * Ts) + 1.76474 / math.exp(3.89411 * Ts))


def d_n2(eps, sig, W, T=1000.0, p_atm=1.0):
    """Binary diffusion coefficient with N2 [cm2/s] (Chapman-Enskog, combining rules)."""
    e12 = math.sqrt(eps * 97.53)
    s12 = 0.5 * (sig + 3.621)
    m12 = 2.0 / (1.0 / W + 1.0 / 28.0134)
    return 0.002628 * math.sqrt(T ** 3 / (m12 / 2.0)) / (p_atm * s12 ** 2 * omega11(T / e12))


# ----------------------------------------------------------------------------- main
def fmt_line(name, est):
    g, eps, sig, dip, pol, zr = est[:6]
    return (f"{name:<19s}{g:d}{eps:10.3f}{sig:10.3f}{dip:10.3f}{pol:10.3f}{zr:10.3f}"
            f"    ! ESTIMATED ({est[6]}, from {len(est[7])} species: "
            f"{' '.join(est[7][:6])}{' ...' if len(est[7]) > 6 else ''})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mech", required=True)
    ap.add_argument("--tran", required=True)
    ap.add_argument("--therm", nargs="*", default=[], help="extra thermo files (reference compositions)")
    ap.add_argument("--out", required=True, help="completed transport file")
    ap.add_argument("--validate", action="store_true", help="leave-one-out test on known species")
    ap.add_argument("--all-thermo", action="store_true",
                    help="estimate every species of the mechanism's THERMO block that has no "
                         "transport data (not only those in the SPECIES list)")
    ap.add_argument("--header", default="", help="comment written at the top of the output file")
    a = ap.parse_args()

    comps = {}
    for f in [a.mech] + a.therm:
        for k, v in thermo_composition(f).items():
            comps.setdefault(k, v)
    refs = read_tran(a.tran)
    species = mech_species(a.mech)
    missing = [s for s in species if s.upper() not in refs]
    if a.all_thermo:
        mech_thermo = thermo_composition(a.mech)
        missing += [s for s in mech_thermo if s not in refs and s not in {m.upper() for m in missing}]
    print(f"{len(species)} species in the mechanism, {len(missing)} without transport data; "
          f"{sum(1 for r in refs if r in comps)} reference species with composition")

    lines, report, failed = [], [], []
    for s in missing:
        el = comps.get(s.upper())
        est = estimate(s, el, refs, comps) if el else None
        if est is None:
            failed.append(s)
            continue
        lines.append(fmt_line(s, est))
        e = {k: int(round(v)) for k, v in el.items()}
        formula = "".join(f"{k}{v}" for k, v in sorted(e.items()))
        report.append((s, formula, est[6], len(est[7]), *[round(x, 3) for x in est[:6]],
                       " ".join(est[7][:12])))
        print(f"  {s:20s} {formula:10s} {est[6]:12s} n={len(est[7]):3d}  eps/k={est[1]:7.2f} K  "
              f"sigma={est[2]:5.3f} A  dip={est[3]:4.2f}  pol={est[4]:5.2f}")
    if failed:
        print(f"[warning] no estimate possible for: {' '.join(failed)}")

    src = Path(a.tran).read_text(errors="replace").rstrip("\n")
    head = "".join(f"! {l}\n" for l in a.header.split("\\n")) if a.header else ""
    Path(a.out).write_text(
        head + src + "\n!\n! ===== Estimated by estimate_transport.py for species missing above "
        "(see the method comment on each line) =====\n" + "\n".join(lines) + "\n")
    rep = Path(a.out).with_suffix(".estimates.csv")
    with open(rep, "w") as f:
        f.write("species;formula;method;n_refs;geom;eps_k;sigma;dipole;polarizability;zrot;references\n")
        for r in report:
            f.write(";".join(map(str, r)) + "\n")
    print(f"Wrote {a.out} ({len(lines)} estimated entries) and {rep}")

    if a.validate:
        print("\nLeave-one-out validation on known species with C, H, O only, 3-7 C atoms, O >= 1:")
        res = {}
        for r, par in refs.items():
            el = comps.get(r)
            if not el or any(k not in ("C", "H", "O") for k in el):
                continue
            if not (3 <= el.get("C", 0) <= 7 and el.get("O", 0) >= 1):
                continue
            est = estimate(r, el, refs, comps)
            if est is None:
                continue
            W = mw(el)
            de = abs(est[1] / par[1] - 1)
            ds = abs(est[2] / par[2] - 1)
            dd = abs(d_n2(est[1], est[2], W) / d_n2(par[1], par[2], W) - 1)
            res.setdefault(est[6], []).append((de, ds, dd))
        for m in ("isomers", "same C,O", "interpolated"):
            v = np.array(res.get(m, []))
            if len(v):
                q = lambda k: (np.median(v[:, k]) * 100, np.percentile(v[:, k], 90) * 100)
                print(f"  {m:12s} n={len(v):4d} | eps/k error median {q(0)[0]:4.1f}% (90%: {q(0)[1]:4.1f}%)"
                      f" | sigma {q(1)[0]:4.1f}% ({q(1)[1]:4.1f}%) | D(N2) {q(2)[0]:4.1f}% ({q(2)[1]:4.1f}%)")


if __name__ == "__main__":
    main()
