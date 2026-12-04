#!/usr/bin/env python3
"""Validate reduced pentanol mechanisms against the detailed one on the real x*.xml points.
Usage: python validate_pent.py NAME=mech.inp [NAME=mech.inp ...]   (first = detailed reference)
Writes rapod/validate/validate.opp, runs Optima++, prints per-dataset max errors."""
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, ".")
import rapod4  # noqa: E402

mechs = [a.split("=", 1) for a in sys.argv[1:] if "=" in a]
root = Path("rapod/validate_synth")
(root / "compiled").mkdir(parents=True, exist_ok=True)
jsr = [f"synth_x0001000{i}" for i in range(1, 9)]
st = [f"synth_x1001000{i}" for i in range(1, 7)] + [f"synth_x4001000{i}" for i in range(1, 9)]
rcm = {}
L = []
for name, f in mechs:
    L += ["MECHMOD", f"USE_NAME v_{name}", f"MECH_FILE {f}",
          f"COMPILE_ZRK {root}/compiled/{name}_ZRK", "END", ""]
for name, _ in mechs:
    L += ["MECHTEST", f"MECHANISM v_{name}", "SOLVER ZRK", "ID ZRK", "THREAD_LIMIT 2",
          "OVERWRITE_RESULTS", "PLOTS false", "TIME_LIMIT 60"]
    for x in jsr + st:
        L.append(f"NAME xml_synth/pent/{x}.xml POINTS {' '.join(map(str, range(1, rapod4.count_points(f'xml_synth/pent/{x}.xml') + 1)))}")
    L += ["END", ""]
inp = root / "validate_synth.opp"
inp.write_text("\n".join(L) + "\n")
if "--no-run" not in sys.argv:
    with open(root / "validate.log", "w") as fl:
        subprocess.run(["./bin/Release/OptimaPP", str(inp)], stdout=fl, stderr=subprocess.STDOUT)

out = Path("outputs") / "validate_synth.opp"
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
print(f"{'dataset':12s}" + "".join(f"{n:>14s}" for n, _ in mechs[1:]))
for x in jsr + st + list(rcm):
    row = f"{x:12s}"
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
