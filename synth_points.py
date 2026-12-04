#!/usr/bin/env python3
"""
synth_points.py - artificial reduction targets spanning the condition ranges of real
experiment files (companion of rapod4.py, like flame_grid.py for flames).

For every real RKD/ReSpecTh file given, one synthetic file is written to xml_synth/<set>/,
same mixture, same facility settings, but with an even grid of conditions:

  shock tube IDT  -> temperature grid over the file's T range (+- margin) at its mean pressure
  RCM IDT         -> constant-volume IDT ("shock tube") at the end-of-compression conditions:
                     Tc, pc from isentropic compression of each datapoint (V0/Vmin of its volume
                     history, thermo of the mechanism); grid over the Tc range at the mean pc.
                     Avoids noisy pre-compression volume traces and the slow variable-volume runs.
  JSR / flow-type -> temperature grid over the file's T range, same p, residence time, species

The measured columns hold placeholders (IDT 10 ms / 200 ms for RCM conditions, mole
fractions 1e-4; Optima++ scales the simulated time with the IDT value) and every file is
marked as synthetic in its <comment>. RAPOD4 compares the reduced mechanism with the detailed
one, so the placeholders never enter the error. Do not use these files for optimization.

Usage:
  python synth_points.py --mech mechanisms/X.inp --set pent xml/x0001*.xml xml/x1001*.xml xml/x4001*.xml
  options: --dT-idt 50  --dT-jsr 50  --margin 25  --out xml_synth
Prints a YAML 'targets:' block to paste into a RAPOD4 job (xml names are relative to xml/).
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rapod4  # noqa: E402  (parse_xml, cantera_fallback)

PATM = 101325.0
P_UNITS = {"atm": PATM, "bar": 1e5, "pa": 1.0, "kpa": 1e3, "mpa": 1e6, "torr": 133.322}


def to_pa(v, u):
    return v * P_UNITS.get((u or "atm").lower(), PATM)


def groups(root):
    """[(dataGroup element, {id: (name, units)}, [ {name: value} ])]"""
    out = []
    for g in root.findall("dataGroup"):
        ids = {p.get("id"): (p.get("name"), p.get("units")) for p in g.findall("property")}
        rows = []
        for dp in g.findall("dataPoint"):
            r = {}
            for c in dp:
                if c.tag in ids:
                    try:
                        r[ids[c.tag][0]] = float(c.text)
                    except (TypeError, ValueError):
                        print(f"  [warning] unreadable value {c.text!r} ({ids[c.tag][0]}) - ignored",
                              file=sys.stderr)
            rows.append(r)
        out.append((g, ids, rows))
    return out


def composition(root):
    X = {}
    for p in root.find("commonProperties").findall("property"):
        if p.get("name") == "initial composition":
            for c in p.findall("component"):
                X[c.find("speciesLink").get("preferredKey")] = float(c.findtext("amount"))
    return X


def grid(lo, hi, step, margin):
    lo, hi = lo - margin, hi + margin
    n = max(2, int(round((hi - lo) / step)) + 1)
    return np.linspace(lo, hi, n)


def replace_first_group(text, new_points):
    """Swap the dataPoints of the first dataGroup, drop all other dataGroups."""
    m = re.search(r"(<dataGroup\b.*?</dataGroup>)", text, re.S)
    g = m.group(1)
    head = re.sub(r"\s*<dataPoint>.*?</dataPoint>", "", g, flags=re.S)
    head = head.replace("</dataGroup>", new_points + "\n    </dataGroup>")
    text = text[:m.start()] + head + text[m.end():]
    first_end = text.find("</dataGroup>", m.start()) + len("</dataGroup>")
    rest = re.sub(r"\s*<dataGroup\b.*?</dataGroup>", "", text[first_end:], flags=re.S)
    return text[:first_end] + rest


def mark(text, note):
    note = f"SYNTHETIC reduction targets ({note}); placeholder values, NOT experimental data"
    if "<comment>" in text:
        return re.sub(r"<comment>.*?</comment>", f"<comment>{note}</comment>", text, count=1, flags=re.S)
    return text.replace("</experiment>", f"    <comment>{note}</comment>\n</experiment>")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xmls", nargs="+")
    ap.add_argument("--mech", required=True, help="mechanism (.inp/.yaml), thermo for RCM compression")
    ap.add_argument("--set", default="synth", help="name of the synthetic set (sub-folder)")
    ap.add_argument("--out", default="xml_synth")
    ap.add_argument("--dT-idt", type=float, default=50.0)
    ap.add_argument("--dT-jsr", type=float, default=50.0)
    ap.add_argument("--margin", type=float, default=25.0)
    a = ap.parse_args()

    gas = None
    outdir = Path(a.out) / a.set
    outdir.mkdir(parents=True, exist_ok=True)
    targets = []
    for f in a.xmls:
        f = Path(f)
        root = rapod4.parse_xml(str(f))
        etype = (root.findtext("experimentType") or "").strip().lower()
        kind = (root.find("apparatus").findtext("kind") or "").strip().lower()
        text = f.read_text(errors="replace")
        text = re.sub(r"&(?!(?:amp|lt|gt|quot|apos|#\d+|#x[0-9a-fA-F]+);)", "&amp;", text)
        gs = groups(root)
        g0, ids0, rows0 = gs[0]
        Ts = [r["temperature"] for r in rows0 if "temperature" in r]
        stem = f"synth_{f.stem}"
        if "ignition delay" in etype:
            pid = next(i for i, (n, _) in ids0.items() if n == "pressure")
            tid = next(i for i, (n, _) in ids0.items() if n == "temperature")
            did = next(i for i, (n, _) in ids0.items() if n == "ignition delay")
            punit = ids0[pid][1]
            if "rapid compression" in kind:
                if gas is None:
                    import cantera as ct
                    yml = Path(a.mech)
                    if yml.suffix != ".yaml":
                        side = yml.with_suffix(".yaml")        # converted file next to the .inp
                        yml = side if side.exists() else rapod4.cantera_fallback(
                            str(yml), Path("rapod") / "_synth")
                    gas = ct.Solution(str(yml))
                X = {k: v for k, v in composition(root).items() if k in gas.species_names}
                Tc, pc = [], []
                hist = {g.get("dataPointLink"): r for g, _, r in gs[1:]}
                for i, r in enumerate(rows0, 1):
                    h = hist.get(str(i))
                    if not h:
                        continue
                    V = np.array([x["volume"] for x in h])
                    gas.TPX = r["temperature"], to_pa(r["pressure"], punit), X
                    s, v = gas.SV
                    gas.SV = s, v * V.min() / V[0]
                    Tc.append(gas.T)
                    pc.append(gas.P)
                if not Tc:
                    print(f"  {f.name}: no volume histories - skipped", file=sys.stderr)
                    continue
                Tg = grid(min(Tc), max(Tc), a.dT_idt, a.margin)
                p = float(np.mean(pc)) / P_UNITS.get((punit or "atm").lower(), PATM)
                note = (f"constant-volume IDT at end-of-compression conditions of {f.name}, "
                        f"Tc {min(Tc):.0f}-{max(Tc):.0f} K, pc {np.mean(pc)/1e5:.1f} bar")
                text = re.sub(r"<kind>\s*rapid compression machine\s*</kind>",
                              "<kind>shock tube</kind>", text)
            else:
                Tg = grid(min(Ts), max(Ts), a.dT_idt, a.margin)
                p = float(np.mean([r["pressure"] for r in rows0]))
                note = f"T grid over {f.name}"
            # placeholder IDT: Optima++ scales the simulated time with the experimental value,
            # so it must be generous (shock tube 10 ms, RCM conditions 200 ms)
            tau_ms = 200.0 if "rapid compression" in kind else 10.0
            u = (ids0[did][1] or "ms").lower()
            tau = tau_ms * {"s": 1e-3, "ms": 1.0, "us": 1e3, "µs": 1e3}.get(u, 1.0)
            pts = "\n".join(f"        <dataPoint><{tid}>{T:.1f}</{tid}><{did}>{tau:g}</{did}>"
                            f"<{pid}>{p:.4g}</{pid}></dataPoint>" for T in Tg)
            metric, tol = "relative", 0.1
        elif "stirred reactor" in kind or "flow reactor" in kind or "concentration" in etype \
                or "stirred" in etype or "outlet" in etype:
            tid = next(i for i, (n, _) in ids0.items() if n == "temperature")
            Tg = grid(min(Ts), max(Ts), a.dT_jsr, 0.0)
            others = [i for i in ids0 if i != tid]
            pts = "\n".join("        <dataPoint>" + f"<{tid}>{T:.1f}</{tid}>"
                            + "".join(f"<{i}>1.0e-4</{i}>" for i in others) + "</dataPoint>"
                            for T in Tg)
            note = f"T grid over {f.name}"
            metric, tol = "log", 0.15
        else:
            print(f"  {f.name}: {etype} / {kind} not supported (flames: use flame_grid.py) - skipped",
                  file=sys.stderr)
            continue
        text = mark(replace_first_group(text, pts), note)
        out = outdir / f"{stem}.xml"
        out.write_text(text)
        n = len(Tg)
        targets.append((out.with_suffix("").as_posix(), n, metric, tol, note))
        print(f"  {out}: {n} points ({note})", file=sys.stderr)

    print("targets:")
    for x, n, m, tol, note in targets:
        print(f"  - {{xml: {x}, points: \"1-{n}\", metric: {m}, tolerance: {tol}}}")


if __name__ == "__main__":
    main()
