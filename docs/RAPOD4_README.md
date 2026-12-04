# RAPOD4: mechanism reduction with Optima++

`rapod4.py` replaces `RAPOD3.py`. Run it from the Optima++ root folder:

```bash
python3 rapod4.py rapod_job1.yaml          # new YAML configuration (recommended)
python3 rapod4.py jobs.csv                 # old jobs.csv still works
python3 rapod4.py rapod_job1.yaml --resume # reuse Optima++ runs that already finished
python3 rapod4.py rapod_job1.yaml --analysis-only   # reference run + species scores only
python3 rapod4.py rapod_job1.yaml --method PFA      # override the method
```

## GUI

```bash
cd /path/to/OptimaPP            # the Optima++ root folder
streamlit run rapod_gui.py
```

The browser opens with six tabs. **Guide** explains how to choose a method for your goal (with the
fuel-pathway case for optimization in detail) and has one-click presets. The other five tabs:

- **Mechanism & method:** pick the mechanism from `mechanisms/`. A *keep rule* can protect a whole
  sub-mechanism by composition (e.g. every species with C = 5 and O ≥ 1) or by a name regex, and the number of
  matching species is shown immediately. The target and keep species are chosen from the
  species of that mechanism, so a name that doesn't exist can't slip in. You also set the solver, threads, method,
  error metric and default tolerance here.
- **Targets:** every file in `xml/` is listed with its experiment type, real datapoint count and T/p range.
  Select files and add them, then edit the points (`all`, `1,5,7` or `1-4`) and the tolerance of each dataset.
- **Advanced:** starting threshold, state sampling, the sensitivity stage, reaction pruning and Optima++ options.
- **Run:** checks the settings and starts `rapod4.py` in the background. It shows the live log and has a Stop button
  that also stops Optima++. The run keeps going if you close the browser.
- **Results:** a chart of error against mechanism size, every evaluated mechanism, the species scores with a filter,
  and download buttons for the reduced mechanisms.

Configurations can be saved and loaded as YAML files, and old `jobs.csv` files can be loaded too. The last started
configuration is reloaded automatically (`rapod_gui_last.yaml`). The GUI needs Streamlit ≥ 1.37.

Requirements: Python 3.9+ with `cantera` (3.x), `numpy`, `pandas`, `scipy`, `pyyaml`.
Optima++ itself must also find Cantera, because the script asks it to build the `.yaml` version of
the mechanism (`COMPILE_CNT`).

## What happens

1. **Reference run.** The detailed mechanism is simulated with `MECHTEST … SAVE_STATES CSV RESULTS_TO_XML`.
2. **Graph analysis.** The transient states in `outputs/<job>_ref.opp/debug/states_<XML>_p<point>_<mech>.csv` are
   matched to the experiments through the `*.info.txt` files, sampled (temperature steps + a log-time grid + the
   heat-release peak) and evaluated with Cantera. The method is **DRG**, **DRGEP** or **PFA**.
   Each species gets a score: the largest threshold ε at which it would still be kept.
   The scores are written to `rapod/<job>/species_scores_<method>.csv`.
3. **Threshold search.** Bisection over ε. Every candidate is built with `MECHMOD REMOVE_SPECIES` and
   simulated by Optima++. The result is compared with the detailed mechanism point by point, and the maximum
   deviation per dataset must stay below the tolerance of that dataset.
4. **Optional sensitivity stage** (DRGASA-like). Borderline species are removed one at a time, ordered by the
   error each removal causes.
5. **Optional reaction pruning.** Reactions with a small normalized contribution to every retained species
   are removed with `REMOVE_REACTION` (duplicates and reverse-written copies are handled together, as
   Optima++ does), again with bisection and validation.

The final mechanism is copied to `mechanisms/<mech>_<method>_<N>sp.inp`. Every candidate is logged in
`rapod/<job>/evaluation_log.csv`, with its species and reaction counts and its error for each dataset.

## Several experiment types in one reduction

Shock tube, RCM, JSR and laminar flame speed targets can be combined. Each dataset has its own tolerance, error
metric (*relative* for IDT/LFS, *log* for concentrations) and, optionally, solver (`solver:` in the target entry,
or the *solver* column in the GUI). With more than one solver, every candidate is still one Optima++ run, with one
MECHTEST block per solver (`ID <solver>`, outputs in `outputs/<run>/<solver>/`). A candidate must pass all of them. Flames need a
transport file that covers every species, and this is checked before the run starts. Every candidate run has a time
limit (by default 5× the reference run), because over-reduced mechanisms can make the flame solver hang.
`--resume` only reuses results that were simulated with the same targets.

The Cantera copy of the mechanism (used only for the importance analysis) is made by Optima++. If that fails, for
example because of Chemkin-Pro `LOWMX/LOWSP/TROEMX/TROESP` keywords in C3Mech, `rapod4.py` converts the mechanism
itself and simplifies those lines for the analysis. The Optima++ simulations always use the exact mechanism.

## Flame database (Zero-RK flames)

```bash
python3 flame_grid.py "xml/LFS_*.xml" --mech mechanisms/<mech>.inp --tran mechanisms/<mech>.tran --db <name>
bin/Release/OptimaPP flamedb_<name>.opp        # builds ZRKFlameDatabases/<name> (seed + grid + data)
```

Then set `flame_database: {name: <name>}` in the config (GUI: Advanced tab). Zero-RK flame targets run in a
`FLAME_DATABASE` block (`LOAD_DATABASE`, `FORCE_RECALCULATE`) on a private copy of the database, starting
from stored solutions. `flame_grid.py --help` lists the options (φ step and range, seed φ/T, threads). See
the Guide for details and the constant-Lewis-number caveat of Zero-RK flames.

## What was wrong with RAPOD3 (and is fixed)

| Problem in RAPOD3 | Effect |
|---|---|
| State file name `states_<xml>_p<pt>_<mech>_mechTest_init_parset.csv` | Optima++ v2.5.2 writes `states_<xml>_p<pt>_<mech>.csv`, so no states were found and the interaction matrix stayed zero |
| Columns read by position (`iloc[i][2:-1]`) | The CSV is now `t, T, p, x_<species>…`, and species are in **alphabetical** order. Species were therefore mismatched (and the last one dropped). Columns are now matched by name |
| Reduced-mechanism `MECHTEST` used `MECHANISM <detailed>` | Every "reduced" test actually re-simulated the detailed mechanism |
| `SIGMAFILE` keyword | It is `SIGMA_FILE` in v2.5 (and a newline was missing after it) |
| `COMPILE_cantera …` without a newline in the reduction loop | It ran into the next keyword |
| `ETOL` of `0,01` read as a string | Compared with numbers incorrectly; decimal commas are now accepted |
| `errfValues` parsed by skipping 11 lines | The table layout changed. The table is now located by its header, but the default metric no longer needs it |
| Target species not in the mechanism were silently ignored | `C5H11OH` is `NC5H11OH` in NUIGMech. Job12 kept only 3 species because of this. Now it stops and suggests similar names |
| States sampled only every 400 K | Missed the induction and low-T periods. Sampling is now much denser |
| "DRG" coefficient computed by zeroing one mole fraction at a time | Not the DRG definition, and it took S Cantera evaluations per state. It now uses the standard rate-based r_AB, which is about 100× faster |

## Note on your installation

In `outputs/job12.opp/solverVersion.log`, OpenSMOKE could not start (`OpenSMOKEpp_BatchReactor.sh: Permission denied`).
On the machine where you run Optima++, do this once:
`chmod +x executables/opensmoke/*.sh`. If the folder is on an NTFS drive under WSL, it must be mounted with the
`metadata` option for chmod to work. Otherwise, copy Optima++ to the Linux filesystem.
