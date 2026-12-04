#!/usr/bin/env python3
"""Compare mechanisms against the EXPERIMENTS (not each other) on the validation runs.
Usage: python compare_exp.py outputs/validate.opp:det,real529,synth519 outputs/validate2.opp:s704,s322
Per dataset: mean |ln(sim/exp)| over points (JSR: over species too, exp > 0 only).
exp(value) - 1 is the typical deviation factor (0.20 = 20 %)."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

cols = []
data = {}    # name -> {(xml, pt, sp): (exp, sim)}
for arg in sys.argv[1:]:
    d, names = arg.split(":")
    for n in names.split(","):
        r = {}
        for sub in ("ZRK", "OS"):
            f = Path(d) / sub / f"mechTestResults_v_{n}.csv"
            if not f.exists():
                continue
            for row in csv.reader(open(f), delimiter=";"):
                if len(row) < 5 or not row[0].lower().endswith(".xml"):
                    continue
                try:
                    e, s = float(row[3]), float(row[4])
                except ValueError:
                    continue
                if any(x.startswith("WARN_NO_IGN") for x in row[5:]):
                    continue
                r[(Path(row[0]).stem, int(row[1]), row[2])] = (e, s)
        data[n] = r
        cols.append(n)

# JSR: ignore measurements below 5 % of that species' maximum in the dataset (detection-level
# values dominate a log metric otherwise)
mx = defaultdict(float)
for k, (e, s_) in data[cols[0]].items():
    mx[(k[0], k[2])] = max(mx[(k[0], k[2])], e)
ok = {k for k, (e, s_) in data[cols[0]].items() if kind(k[0]) != "JSR" or e >= 0.05 * mx[(k[0], k[2])]}
common = ok & set.intersection(*(set(k for k, (e, s) in v.items() if e > 0 and s > 0) for v in data.values()))
by = defaultdict(lambda: defaultdict(list))
for n in cols:
    for k in common:
        e, s = data[n][k]
        by[k[0]][n].append(abs(math.log(s / e)))
def kind(x):
    """Dataset type from the file name: Windows ids (x0001/x1001/x4001) or Linux names."""
    u = x.upper()
    if u.startswith("X0001") or u.startswith("JSR"):
        return "JSR"
    if u.startswith("X1001") or u.startswith("HPST") or u.startswith("ST"):
        return "ST IDT"
    if u.startswith("X4001") or u.startswith("RCM"):
        return "RCM IDT"
    return "other"


print(f"{'dataset':18s}{'type':8s}{'n':>5s}" + "".join(f"{c:>10s}" for c in cols))
tot = defaultdict(list)
for x in sorted(by):
    n = len(by[x][cols[0]])
    print(f"{x:18s}{kind(x):8s}{n:5d}" + "".join(f"{sum(by[x][c]) / n:10.3f}" for c in cols))
    for c in cols:
        tot[(kind(x), c)] += by[x][c]
print()
for t in ("JSR", "ST IDT", "RCM IDT"):
    print(f"{'ALL ' + t:23s}{len(tot[(t, cols[0])]):5d}" + "".join(
        f"{sum(tot[(t, c)]) / max(1, len(tot[(t, c)])):10.3f}" for c in cols))
