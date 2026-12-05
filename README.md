# rapod-optima

Mechanism reduction (RAPOD4) and experimental-point selection (Datared) for
Optima++ based n-pentanol combustion mechanism work.

The reduction runs with one of two simulation backends:

* **Optima++** (`backend: optima`): Optima++ runs every simulation, as before. The job works in an
  Optima++ installation (the folder that contains `bin/`, `mechanisms/`, `xml/`, `settings/`). Either
  start `rapod4.py` there, or point to it with `--root /path/to/OptimaPP` (or `optima_root:` in the
  job file); the scripts themselves can stay in this repository.
* **Standalone Cantera** (`backend: cantera`): no Optima++ needed. `rapod_standalone.py` reads the
  ReSpecTh XML files, builds the candidate mechanisms with Cantera and simulates shock-tube and RCM
  ignition delays, jet-stirred reactors and laminar flame speeds itself. The working folder only needs
  `mechanisms/` and `xml/`; Chemkin (`.inp` + transport) and Cantera `.yaml` mechanisms both work.

`backend: auto` (the default) uses Optima++ when its executable is found, and Cantera otherwise.

In the GUI all of this is set in the sidebar: the **working folder** (the Optima++ installation, or any
folder with `mechanisms/` and `xml/`) and the **simulation backend**. Time limits and the Optima++
executable are on the *Advanced* tab. Saving a configuration stores the folder (`optima_root`), the backend
and the limits in the job file; loading one switches to its folder. The last folder is remembered
between sessions in `~/.rapod_gui.yaml`.

Optima++ itself, the mechanisms (NUIGMech, C3Mech) and the Zero-RK binaries are **not** part of this repository.

## Contents

| File | Purpose |
|---|---|
| `rapod4.py` | Graph-based reduction (DRG, DRGEP, PFA) driven by Optima++ or standalone Cantera runs: threshold bisection, sensitivity stage, reaction pruning, keep rules, selective two-zone mode. |
| `rapod_standalone.py` | Standalone backend: ReSpecTh conditions, Cantera-built candidate mechanisms, Cantera reactor/flame simulations in parallel. |
| `rapod_gui.py` | Streamlit front end for everything below: job setup, targets, point selection, helper tools, run/stop, results. |
| `datared_core.py` | Datared selection engine (k-medoids / grid / direct optimisation, energy-distance scoring), no Streamlit. |
| `datared_xml.py` | Datared straight from ReSpecTh XML files: builds the point table, selects k points, writes RAPOD targets or an Optima++ `POINT_WEIGHTS` block. |
| `Datared_gui_vG7D.py` | The original Datared Streamlit GUI (CSV based, v2.03). |
| `synth_points.py` | Synthetic condition grids from real XML files (placeholder values, only for reduction). |
| `flame_grid.py`, `estimate_transport.py`, `c3_cantera_swap.py` | Flame databases, transport estimates for species without data, C3Mech Cantera blocks. |
| `validate_pent.py`, `validate_synth.py`, `compare_exp.py` | Validation of reduced mechanisms against the detailed one and the experiments. |
| `gui_diag.py` | Times the imports and a headless GUI run to find out why the page loads slowly. |
| `linux_setup_check.sh` | Checks a Linux machine (noexec mounts, libraries, Python packages, Zero-RK). |
| `pent_zrk_lx.yaml`, `pent_synth.yaml`, `sa_test.yaml`, `lump_concept.yaml` | Example jobs. `pent_zrk.yaml` is the same job with the Windows `x*.xml` file names. |
| `executables/scripts/` | Zero-RK flame solver scripts of Optima++ with a serial fallback when MPI is missing (derived from Optima++, GPL v3). |
| `xml/` | The n-pentanol experiment files (ReSpecTh XML). |
| `docs/` | `rapod_guide.md` (user guide), `RAPOD4_README.md`, `RAPOD4_selective_NOTES.md`. |
| `tests/` | Smoke tests (compilation, config parsing, Datared on the bundled XML files) and standalone-backend tests (GRI-Mech 3.0, synthetic methane XML files). |

## Requirements

Python 3.10 or newer (developed on 3.13, the Linux machine uses 3.14):
`pip install -r requirements.txt`. Cantera is needed for the graph analysis and RCM compression conditions;
Optima++ runs the simulations.

## Quick start

```
# GUI
streamlit run rapod_gui.py --server.fileWatcherType none

# reduction from the command line, inside the Optima++ root folder
python rapod4.py pent_zrk_lx.yaml

# the same from anywhere: the Optima++ installation is the working folder
python rapod4.py pent_zrk_lx.yaml --root /path/to/OptimaPP

# without Optima++: Cantera simulates everything (paths relative to the current folder)
python rapod4.py my_job.yaml --backend cantera

# 40 representative points of all experiments as a RAPOD targets block
python datared_xml.py xml/*.xml --mech mechanisms/<mech>.yaml --k 40 --rapod targets.yaml
python datared_xml.py xml/*.xml --scan 10:60:10        # how many points are enough?
```

Paths in the job files are relative to the working folder (the Optima++ root, or `--root`). The mechanism files used by the examples
(`mechanisms/C3Mech401_nC5OH_s718_A_cantera.inp`, `NUIGMech1.1_2110_s704_OPT_Q.inp`) have to be copied there.
If a `.yaml` conversion of a mechanism lies next to its `.inp`, it is used for the Cantera analysis.

## Standalone backend: what is simulated how

| Experiment (ReSpecTh) | Cantera model | Compared quantity |
|---|---|---|
| ignition delay, shock tube | adiabatic constant-volume reactor | IDT from `<ignitionType>` (d/dt max, max, baseline intercepts, concentration) on p, T or a species (OH* → OH) |
| ignition delay, RCM | volume history of the `dataPointLink` group as a moving wall; IDT from the end of compression | as above |
| jet-stirred reactor | isothermal, constant pressure, residence time, run to steady state (30 τ) | outlet mole fractions of the measured species |
| laminar burning velocity | freely propagating flame, mixture-averaged transport | flame speed |

Plug flow reactors and concentration-time profiles are not supported in standalone mode, and neither are
the `errf` metric and flame databases (both are Optima++ features). The reducer always compares a candidate
with the detailed mechanism simulated the same way, so the models only need to be self-consistent. They are
close to, but not identical with, the Optima++ solvers.

Zero-RK is used through Optima++ only. A standalone Zero-RK backend would plug in the same way
(a runner class with the `OptimaRunner` interface), but is not written yet.

## Status

Standalone backend tested (Python 3.13, Cantera 3.2) with GRI-Mech 3.0 on synthetic methane shock tube,
RCM, JSR and flame-speed files, including sensitivity stage, reaction pruning, lumping and `--resume`;
the bundled n-pentanol XML files are read correctly, but not yet simulated (no mechanism here).

Optima++ backend tested (Linux, Zero-RK, Python 3.13, Cantera 3.2): selective reduction on a NUIGMech s322 subset with
synthetic targets (see `docs/RAPOD4_selective_NOTES.md`); Datared selection from the bundled XML files;
the GUI tabs run headless.

Not tested yet: real runs on NUIGMech s704 / C3Mech with the measured targets; the Windows branches
(`taskkill`, `OptimaPP.exe` lookup); the validation tools from inside the GUI; the Streamlit page on the
Linux machine with Python 3.14 (it loaded indefinitely, run `python3 gui_diag.py` there).

## Data and licences

The XML files are literature data in ReSpecTh format (Dagaut, Pelucci, ... sets): check the sources before
publishing the repository. `executables/scripts/*.py` are modified copies of Optima++ files (GPL v3).
No licence has been chosen for the rest.
