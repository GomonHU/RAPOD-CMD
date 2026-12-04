# rapod-optima

Mechanism reduction (RAPOD4) and experimental-point selection (Datared) for
Optima++ based n-pentanol combustion mechanism work.

This repository is an **overlay for an Optima++ installation**: its files sit in the Optima++ root
folder (the one that contains `bin/`, `mechanisms/`, `xml/`, `settings/`). Copy or symlink them there,
or clone the repository into that folder. Everything is run from that root.

Optima++ itself, the mechanisms (NUIGMech, C3Mech) and the Zero-RK binaries are **not** part of this repository.

## Contents

| File | Purpose |
|---|---|
| `rapod4.py` | Graph-based reduction (DRG, DRGEP, PFA) driven by Optima++ runs: threshold bisection, sensitivity stage, reaction pruning, keep rules, selective two-zone mode. |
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
| `tests/` | Smoke tests (compilation, config parsing, Datared on the bundled XML files). |

## Requirements

Python 3.10 or newer (developed on 3.13, the Linux machine uses 3.14):
`pip install -r requirements.txt`. Cantera is needed for the graph analysis and RCM compression conditions;
Optima++ runs the simulations.

## Quick start

```
# GUI
streamlit run rapod_gui.py --server.fileWatcherType none

# reduction from the command line
python rapod4.py pent_zrk_lx.yaml

# 40 representative points of all experiments as a RAPOD targets block
python datared_xml.py xml/*.xml --mech mechanisms/<mech>.yaml --k 40 --rapod targets.yaml
python datared_xml.py xml/*.xml --scan 10:60:10        # how many points are enough?
```

Paths in the job files are relative to the Optima++ root. The mechanism files used by the examples
(`mechanisms/C3Mech401_nC5OH_s718_A_cantera.inp`, `NUIGMech1.1_2110_s704_OPT_Q.inp`) have to be copied there.
If a `.yaml` conversion of a mechanism lies next to its `.inp`, it is used for the Cantera analysis.

## Status

Tested (Linux, Zero-RK, Python 3.13, Cantera 3.2): selective reduction on a NUIGMech s322 subset with
synthetic targets (see `docs/RAPOD4_selective_NOTES.md`); Datared selection from the bundled XML files;
the GUI tabs run headless.

Not tested yet: real runs on NUIGMech s704 / C3Mech with the measured targets; the Windows branches
(`taskkill`, `OptimaPP.exe` lookup); the validation tools from inside the GUI; the Streamlit page on the
Linux machine with Python 3.14 (it loaded indefinitely, run `python3 gui_diag.py` there).

## Data and licences

The XML files are literature data in ReSpecTh format (Dagaut, Pelucci, ... sets): check the sources before
publishing the repository. `executables/scripts/*.py` are modified copies of Optima++ files (GPL v3).
No licence has been chosen for the rest.
