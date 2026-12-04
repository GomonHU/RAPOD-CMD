#!/usr/bin/env python3
"""Activate the 'For Cantera/FlameMaster users' blocks of a C3Mech-style Chemkin file.

C3Mech writes collider-specific fall-off (LOWMX/LOWSP, TROEMX/TROESP) for Chemkin-PRO and
OpenSMOKE++, and gives an equivalent Cantera form (one reaction per bath gas) as a commented
block. This script comments out the first and uncomments the second:

    python3 c3_cantera_swap.py in.inp out.inp
"""
import re
import sys

CK_START = re.compile(r"For\s+Chemkin-PRO/OpenSMOKE\+\+\s+users", re.I)
CK_END = re.compile(r"Chemkin-PRO/OpenSMOKE\+\+\s+format\s+END", re.I)
CT_START = re.compile(r"For\s+Cantera/FlameMaster\s+users", re.I)
CT_END = re.compile(r"Cantera/FlameMaster\s+format\s+END", re.I)


def swap(lines):
    out, state, n_ck, n_ct = [], None, 0, 0
    for line in lines:
        s = line.strip()
        if s.startswith("!") and CK_END.search(s):
            state = None
        elif s.startswith("!") and CK_START.search(s):
            # some blocks are closed by a second "For Chemkin-PRO" marker instead of "END"
            state = None if state == "CK" else "CK"
            n_ck += state == "CK"
        elif s.startswith("!") and CT_END.search(s):
            state = None
        elif s.startswith("!") and CT_START.search(s):
            state = "CT"
            n_ct += 1
        elif state == "CK" and s and not s.startswith("!"):
            line = "!CK! " + line                     # Chemkin-PRO only line
        elif state == "CT" and s.startswith("!"):
            lead = line[: len(line) - len(line.lstrip())]
            body = line.lstrip()
            body = body[2:] if body.startswith("!!") else body[1:]
            line = lead + body                        # one comment level removed
        out.append(line)
    return out, n_ck, n_ct


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    lines = open(src, errors="replace").read().splitlines()
    out, n_ck, n_ct = swap(lines)
    open(dst, "w").write("\n".join(out) + "\n")
    left = [l for l in out if re.match(r"\s*(LOW|TROE|SRI|PLOG|HIGH)(MX|SP)\b", l, re.I)]
    print(f"{n_ck} Chemkin-PRO blocks commented out, {n_ct} Cantera blocks activated; "
          f"{len(left)} MX/SP lines left active")
