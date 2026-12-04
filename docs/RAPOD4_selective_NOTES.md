# RAPOD4 selective reduction: notes (2026-11-24)

Quick check that the right `rapod4.py` is in place: `python rapod4.py --help` shows
"Selective mode (selective.enabled)" in the workflow text, and the file contains `def resolve_optima`.
Existing configs keep working unchanged.

## What is new
- **Selective (two-zone) reduction**: new `selective:` config block and GUI switch (Setup tab, keep-rule section).
  - The `keep_rule` (composition and/or regex) defines only the *candidate* core, e.g. all C5 oxygenates.
  - 3a, core stage: candidates are scored by DRGEP from `core_sources` (the fuel). The core threshold is bisected
    while the base chemistry is complete; the core may use `error_share` x tolerance (default 0.5).
  - 3b, base stage: the rest is scored from the target species (`core_as_sources: false`, the default)
    and bisected with the full tolerance, with the kept core protected.
  - Reaction pruning never removes reactions of kept core species (`protect_core_reactions: true`).
  - Several fuels: one keep rule can cover several cores (composition rule OR regex), e.g.
    C5 oxygenates + `regex: "^(C3H8|NC3H7|IC3H7)"` with `core_sources: [NC5H11OH, C3H8]`.
  - Outputs: `rapod/<job>/core_species.txt`, `core_dropped.txt`, `core_scores_<method>.csv`,
    `species_scores_<method>_base.csv`.
- **Final mechanism name includes the job name**: `mechanisms/<mech>_<method>[_sel]_<N>sp_<job>.inp`
  (before, two jobs with the same final size overwrote each other's file).
- **Windows**: hung Optima++ runs are killed with `taskkill /T` (the old code could not stop them on Windows);
  `optima:` also finds `OptimaPP.exe` automatically (as given, with `.exe`, `OptimaPP.exe` in the root,
  or in `bin\Release\`).
- **GUI on Windows**: Start is no longer blocked by "Optima++ not found" when the executable is `OptimaPP.exe`;
  Stop uses `taskkill /T`; the "still running?" check no longer calls `os.kill(pid, 0)`, which on Windows
  sends Ctrl+C to the run. These Windows branches have not been run on Windows yet.

## Config block
```yaml
selective:
  enabled: true
  core_sources: [NC5H11OH]     # empty = target species matching the keep rule
  core_eps: auto               # auto = bisection, or a number (e.g. 1e-3)
  max_evaluations: 8           # Optima++ runs for the core stage
  error_share: 0.5             # core may use this fraction of each tolerance
  protect_core_reactions: true
  core_as_sources: false       # true: base search also starts from the core (larger)
```

## Test results (Linux, Zero-RK, synthetic 20 atm shock-tube IDTs, 5 % tolerance)
NUIGMech1.1 s322 subset (322 sp / 2096 rx):

| case | species | reactions | core reactions intact |
|---|---|---|---|
| pentanol, no keep rule | 182 | 892 | - |
| pentanol, old keep rule (70 C5 oxygenates) | 205 | 893 | 238/307 |
| pentanol, selective | 187 | 801 | 239/239 (core 42 of 70) |
| pentanol/propane blend, old keep rule | 221 | 978 | 314/446 |
| blend, selective, two cores | 181 | 878 | 291/291 (core 39 of 79) |
| blend, selective, pentanol core only | 181 | 866 | 224/224 (core 33 of 70) |

Not yet tested: NUIGMech s704 / C3Mech with real experimental targets; running on Windows.
