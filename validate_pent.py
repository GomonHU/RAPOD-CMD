#!/usr/bin/env python3
"""Validate reduced pentanol mechanisms against the detailed one on the real measured points (x*.xml on Windows, descriptive names on Linux).
Usage: python validate_pent.py NAME=mech.inp [NAME=mech.inp ...]   (first = detailed reference)
Writes rapod/validate/validate.opp, runs Optima++, prints per-dataset max errors."""
import math
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, ".")
import rapod4  # noqa: E402

mechs = [a.split("=", 1) for a in sys.argv[1:] if "=" in a]
root = Path("rapod/validate")
(root / "compiled").mkdir(parents=True, exist_ok=True)
# Windows ids -> Linux file names (same data). Whichever exists in xml/ is used.
NAMES = {
    "x00010001": "JSR_Dagaut_phi035", "x00010002": "JSR_Dagaut_phi050", "x00010003": "JSR_Dagaut_phi100",
    "x00010004": "JSR_Dagaut_phi200", "x00010005": "JSR_Dagaut_phi400", "x00010006": "JSR_Pelucci_phi05",
    "x00010007": "JSR_Pelucci_phi10", "x00010008": "JSR_Pelucci_phi20",
    "x10010001": "HPST_phi05p15", "x10010002": "HPST_phi05p30", "x10010003": "HPST_phi10p15",
    "x10010004": "HPST_phi10p30", "x10010005": "HPST_phi20p15", "x10010006": "HPST_phi20p30",
    "x40010001": "RCM_phi05p15mix1", "x40010002": "RCM_phi05p15mix2", "x40010003": "RCM_phi05p30mix1",
    "x40010004": "RCM_phi05p30mix2", "x40010005": "RCM_phi10p15", "x40010006": "RCM_phi10p30",
    "x40010007": "RCM_phi20p15", "x40010008": "RCM_phi20p30",
}


def _pick(xid):
    return xid if Path(f"xml/{xid}.xml").exists() else NAMES[xid]


jsr = [_pick(f"x0001000{i}") for i in range(1, 9)]
st = [_pick(f"x1001000{i}") for i in range(1, 7)]
rcm = {_pick(f"x4001000{i}"): None for i in range(1, 9)}
L = []
for name, f in mechs:
    L += ["MECHMOD", f"USE_NAME v_{name}", f"MECH_FILE {f}",
          f"COMPILE_OS {root}/compiled/{name}_OS", f"COMPILE_ZRK {root}/compiled/{name}_ZRK", "END", ""]
for name, _ in mechs:
    L += ["MECHTEST", f"MECHANISM v_{name}", "SOLVER ZRK", "ID ZRK", "THREAD_LIMIT 2",
          "OVERWRITE_RESULTS", "PLOTS false", "TIME_LIMIT 60"]
    for x in jsr + st:
        L.append(f"NAME xml/{x}.xml POINTS {' '.join(map(str, range(1, rapod4.count_points(f'xml/{x}.xml') + 1)))}")
    L += ["END", "", "MECHTEST", f"MECHANISM v_{name}", "SOLVER OS", "ID OS", "THREAD_LIMIT 2",
          "OVERWRITE_RESULTS", "PLOTS false", "TIME_LIMIT 400"]
    for x in rcm:
        n = rapod4.count_points(f"xml/{x}.xml")
        L.append(f"NAME xml/{x}.xml POINTS {(n + 1) // 2}")     # middle point of each RCM file
    L += ["END", ""]
inp = root / "validate.opp"
inp.write_text("\n".join(L) + "\n")
if "--no-run" not in sys.argv:
    with open(root / "validate.log", "w") as fl:
        subprocess.run([rapod4.resolve_optima(os.path.join(".", "bin", "Release", "OptimaPP")), str(inp)], stdout=fl, stderr=subprocess.STDOUT)

out = Path("outputs") / "validate.opp"
res = {}
for name, _ in mechs:
    r = {}
    for sub in ("ZRK", "OS"):
        r.update(rapod4.OptimaRunner._read_results(out / sub, f"v_{name}"))
    res[name] = r
ref = res[mechs[0][0]]
floor = {}
for k, v in ref.items():
    if math.isfinite(v):
        floor[(k[0], k[2])] = max(floor.get((k[0], k[2]), 0.0), 0.02 * abs(v))
print(f"{'dataset':18s}" + "".join(f"{n:>14s}" for n, _ in mechs[1:]))
for x in jsr + st + list(rcm):
    row = f"{x:18s}"
    for name, _ in mechs[1:]:
        e, nfail = 0.0, 0
        for k, v in ref.items():
            if k[0] != x or not math.isfinite(v):
                continue
            w = res[name].get(k, float("nan"))
            if not math.isfinite(w):
                nfail += 1
                continue
            fl = floor[(k[0], k[2])]
            if abs(v) < fl:
                ek = abs(w - v) / fl
            elif x in jsr and v > 0 and w > 0:
                ek = abs(math.log(w / v))
            else:
                ek = abs(w - v) / abs(v)
            e = max(e, ek)
        row += f"{e:13.3f}" + ("*" if nfail else " ")
    print(row)
print("(JSR: max |ln(red/det)|; IDT: max relative difference; * = some points failed)")
