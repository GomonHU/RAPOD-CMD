# Choosing a reduction strategy

Start from **what the reduced mechanism will be used for**. That decides the method, the target species, the
tolerance, and whether the optional stages are safe to use. The methods differ in how they decide that a species
is "needed".

The reduction runs as a pipeline; in the GUI each stage has its own box on the **🧪 Reduction methods** tab:

| Stage | What it removes | How it decides | Runs |
|---|---|---|---|
| ① Reference + sampling | - | detailed mechanism at the targets | always |
| ② Graph selection (DRG / DRGEP / PFA, optionally selective) | species | dependence on the targets, threshold bisection | always |
| ③ Error-based elimination | species | error caused by removing each one | optional |
| ④ Reaction pruning | reactions | contribution to the retained species | optional |
| ⑤ Isomer lumping | species (merged) | interchangeable isomers, stable shares | optional |

Mechanism, species, keep rule / selective mode and accuracy are on **⚙️ Mechanism & species**; Optima++
settings and flame databases on **🔧 Advanced**.

## The three graph methods

All three start from the **target species** and follow the dependencies between species, computed from reaction
rates at the sampled states of your reference simulations. A species is kept if the path from a target to it is
strong enough (score ≥ ε).

| | DRG | DRGEP | PFA |
|---|---|---|---|
| Edge strength r<sub>AB</sub> | share of A's reactions (by absolute rate) that involve B | net contribution of B's reactions to A's production or consumption | production *and* consumption flux of A through B, first and second generation |
| Along a path | weakest link counts (no decay) | values are **multiplied**, so importance fades with distance | weakest link, but indirect links through one intermediate are added |
| Typical ε | 0.05 – 0.3 | 0.001 – 0.05 | 0.1 – 0.5 |
| Mechanism size at a given accuracy | largest (conservative) | **smallest** | between the two |
| Keeps minor parallel channels? | yes, if they touch an important species | often **no**: weak side branches far from the targets are cut | yes, because both flux directions and 2-step links are counted |
| Typical failure | little reduction; noisy coupling to bath gases or third bodies keeps species | drops a branch that is small for the targets but matters for something you didn't target | slightly more species than DRGEP |
| Best for | safe first pass; speciation where many intermediates are measured | global properties (IDT, flame speed) and compact mechanisms | keeping **reaction pathways** intact, e.g. a fuel sub-mechanism, low-T branching |

**Rule of thumb:** use DRGEP when only the *outputs* matter, PFA when the *pathways* matter, and DRG when you want
to be safe and size is secondary.

## Goal-based recommendations

### 1. Keep the fuel's pathways for later parameter optimization
*Example: a reduced NUIGMech for many Optima++ OPTIMIZATION runs on n-pentanol data.*

The reduced mechanism has to reproduce the **targets** and also contain **every reaction whose parameters you
intend to optimize**, along with the partners those reactions need. If the sensitivities are similar between the
detailed and reduced mechanisms, the optimized parameters can be transferred back. DRG-type methods only guarantee
the first part. In the 1 % DRGEP test on NUIGMech, ignition delays stayed within 1 %, yet 79 of the 187 C5
oxygenates were removed.

Recommended settings:
- **Method: PFA.** It counts both production and consumption fluxes and indirect links, so fuel branches are less
  likely to be cut.
- **Keep rule:** protect the fuel sub-mechanism by composition, e.g. *C = 5, O ≥ 1* for n-pentanol (187 species in
  NUIGMech). Check `rapod/<job>/protected_by_rule.txt`. A regex on names such as `C5H1[01]OH|C5H9OH|C5OHKET`
  is an alternative.
  - *Protect only* (default): those species are kept, and their partners are kept only if the targets need them.
    This gives a moderate size (about 437 species at ε = 0.01 with DRGEP). Some of their reactions can disappear
    when a partner is removed.
  - *Protect + follow dependencies*: the graph search also starts from every protected species, so their reactions
    stay complete. It is the safest choice for optimization, but much larger (about 655 species at ε = 0.01).
- **Targets:** fuel, O2, OH, HO2, H, plus species that measure the low-T branch if you have RCM/JSR data (H2O2,
  CH2O, a fuel-specific product). Add the measured species of each JSR/flow-reactor dataset as per-dataset targets.
- **Tolerance:** tight, 1 – 2 %. Optimization relies on small differences between parameter sets, so the reduced
  model should sit well inside the experimental scatter (σ ≈ 10 – 16 % for your IDT data).
- **Targets for the reduction:** include *all* conditions you will optimize against, covering the whole T, p and φ
  range. A mechanism reduced at 30 bar is not validated at 15 bar.
- **Sensitivity stage:** optional. It only removes species whose removal is checked by simulation, but it tunes the
  mechanism to the reduction targets.
- **Reaction pruning: off.** It removes reactions, and therefore parameters, that you may want to optimize.
  Duplicates and reverse-written copies are removed together.
- **Afterwards:** run an Optima++ `SENSITIVITY` job with the detailed and reduced mechanisms on a few
  representative points, and check that the top-ranked reactions and their sensitivity coefficients agree.

### 2. Global combustion properties (ignition delay, flame speed)
- **Method: DRGEP.**
- Targets: fuel, O2, OH, HO2, H (CO and H2O for flames).
- Tolerance 5 % (relative), or about 2 % if the data scatter is small.
- Sensitivity stage **on**; reaction pruning optional.

### 3. Speciation (JSR, flow reactor, flame species profiles)
- **Method: DRG or PFA.**
- Add every measured species as a per-dataset target (the *extra target species* column).
- **Error metric: log.** Concentrations span orders of magnitude, and a relative error near zero is meaningless.
  A tolerance of 0.1 corresponds to about 10 %.
- Reaction pruning **off**, or use a small number of evaluations.

### 4. Smallest possible mechanism (CFD)
- **Method: DRGEP**, tolerance 5 – 10 %, sensitivity stage **on** (raise *max candidates*), reaction pruning **on**.
- Check the final mechanism outside the reduction targets before use.

## Combining experiment types

Shock tube, RCM, JSR, flow reactor and laminar flame speed datasets can be reduced **together** in one job:

- The importance score of a species is its maximum over the sampled states of *every* simulation. A species
  that matters only in the JSR, or only in the flame, is kept.
- Every dataset has its own tolerance and its own **metric**: *relative* for ignition delay and flame speed,
  *log* for species concentrations. The GUI suggests one when you add an XML. A candidate mechanism passes only if
  every dataset passes, and the log shows which experiment type limits the reduction.
- Every dataset can also use its **own solver** (the *solver* column of the Targets tab), e.g. OpenSMOKE for
  shock tube, RCM and JSR and Zero-RK for flame speed. Each solver gets its own MECHTEST block in the same
  Optima++ run, and every dataset is compared with the detailed mechanism simulated by the *same* solver, so
  differences between solvers do not count as reduction error. The mechanism is compiled once per solver used.
  Zero-RK needs its executables linked in `executables/zero-rk/` (for flames
  `premixed_steady_flame_solver.x` or `premixed_unsteady_flame_solver.x`). The GUI warns if they are missing.
- **Flames** need a transport file that covers *every* species of the mechanism. OpenSMOKE stops otherwise. They
  are also by far the slowest simulations (tens of minutes per point for a ~700-species mechanism). Use a few
  representative points (lean, stoichiometric and rich at one temperature). Flame states are sampled across the
  reaction zone instead of in time.
- Over-reduced mechanisms can make a solver hang, flames especially. Each candidate run therefore has a time
  limit (by default 5× the reference run). A run that exceeds it is stopped and counted as failed.

## Flame speeds with Zero-RK: use a flame database

Zero-RK's flame solver often fails or hangs when it starts **cold** at the measured conditions. In a test, a
hydrogen flame was still unconverged after 10 minutes. Starting from a converged neighbouring flame, the steady
solver needs seconds. Optima++ supports this with its `FLAME_DATABASE` block, and RAPOD4 uses it automatically
when a database is selected (Advanced tab → *Flame database*).

**1. Build the database once, for the detailed mechanism** (Advanced tab → *Build a new flame database*, or
`flame_grid.py` on the command line):
- One easy **seed flame** is solved from scratch: slightly rich (φ ≈ 1.1) at the highest unburned temperature
  of your data. Fast flames converge best.
- **Synthetic grid xmls** (`xml_flamegrid/<name>/`) cover the range of your measurements with a regular φ grid
  (default step 0.05, with a margin) at each temperature and pressure. They are *not* data: their burning
  velocities are placeholders, and they only serve to fill the database.
- Optima++ walks from the seed to every grid point and every measured point in small T / p / φ steps
  (continuation) and stores each converged flame. For n-pentanol (10 files, 94 points) this means 68 grid
  flames plus the measured points, a few hours of CPU time, run in parallel with *Threads*.
- Every species needs **transport data**, otherwise the flame solver stops. The build tool checks this first.

**2. Reduce with it.** Zero-RK flame targets then run in a `FLAME_DATABASE` block with `FORCE_RECALCULATE`:
- Every candidate starts from the closest stored flame of the detailed mechanism, which a skeletal mechanism
  accepts as a starting guess. In the hydrogen test, each candidate flame took 0.5–2 s instead of hanging.
- RAPOD4 works on a **private copy** (`<name>__rapod_<job>`), because every candidate adds its solutions to
  the database it loads. Your master database is never modified.
- The reference flame profiles for the graph analysis are read from the database solutions, because
  `SAVE_STATES` does not work in `FLAME_DATABASE` blocks.

**Zero-RK flame physics: constant Lewis numbers.** Zero-RK's steady flame solver supports only the
`ConstantLewis` transport model: the Lewis numbers are computed once per flame (mixture-averaged, at the inlet
composition). For hydrogen this gave flame speeds 17–25 % off OpenSMOKE (mixture-averaged) away from φ = 1,
and within 1 % at φ ≈ 1. For dilute heavy fuels such as n-pentanol in air the effect should be much smaller,
but **check a few points against OpenSMOKE or Cantera** before using Zero-RK flame speeds against
experiments. For the reduction itself this does not matter: every candidate is compared with the detailed
mechanism run through the same solver.

## Synthetic target points instead of measured ones

The reduction error is always reduced vs. detailed mechanism, never vs. experiment, so only
the *conditions* of the targets matter. `synth_points.py` writes, for each real file, a synthetic
file with an even grid over its condition range (same mixture, pressure, residence time):

    python synth_points.py --mech mechanisms/<mech>.inp --set <name> xml/x0001*.xml xml/x1001*.xml xml/x4001*.xml

- shock tube IDT: T grid (50 K, +-25 K margin) at the file's mean pressure
- RCM IDT: constant-volume IDT at the end-of-compression Tc, pc (isentropic, from each point's
  volume history). This avoids noisy pre-compression volume traces (Zero-RK diverges on
  them) and the slow variable-volume simulations, so everything runs in Zero-RK.
- JSR: T grid (50 K) over the file's range.

Files go to `xml_synth/<name>/`, are marked SYNTHETIC in `<comment>`, and carry placeholder
values (never use them for optimization). It prints a `targets:` block for the job YAML.
Set `job_time_limit` (e.g. 60 s): points the detailed mechanism cannot finish are dropped.

Pentanol test (C3Mech401_nC5OH_s718_A, same settings), checked afterwards on all real JSR and
shock-tube points plus one RCM point per file:

| targets | species / reactions | worst JSR (max ln ratio) | worst IDT |
|---|---|---|---|
| 37 measured points | 529 / 3821 (no pruning) | 0.43 (x00010002, C2H2 at 770 K) | 3.4 % |
| 163 synthetic points | 519 / 2915 | 0.079 | 5.9 % |

Measured points leave gaps (datasets or temperatures not selected); a grid covers the range.
Recommended: reduce on a synthetic grid, then validate on the real points (`validate_pent.py`).

## Checkpoints: don't repeat the preliminary runs

`checkpoints: true` (default) stores in `rapod/_checkpoints/`:
- the reference run of the detailed mechanism (results, state files, Cantera file),
- the graph scores (per method, sampling settings and source species),
- every candidate evaluation (results + skeletal mechanism).

The key is the content of the mechanism, transport file and target xml files plus points and
solvers. Any other job with the same key reuses them, whatever its name, tolerances, method
or stage settings. Only what actually changed is simulated. Pentanol test (Zero-RK, 8 points):
first job 8 min; the same job under a new name 1.5-3 min, where only the new stage ran.
Delete `rapod/_checkpoints` to start clean. Not used with the errf metric.

## Isomer lumping (optional stage 6)

`lumping: {enabled: true}` merges isomers outside the protected set and outside the core into
their most abundant member, after species reduction and reaction pruning:
- candidates: same elemental composition, >= `min_carbon` C atoms, Gibbs energy within
  `thermo_tolerance` x RT of the representative (600-1500 K);
- never lumped together: isomers linked by an isomerisation reaction (e.g. RO2 <-> QOOH;
  lumping would delete that step);
- pool shares from the sampled states, per dataset; a group is used only if every member's
  share stays within a factor exp(`share_tolerance`) (default 0.7 = factor 2) across datasets.
  Short-lived isomers (share varying by orders of magnitude) fail this test - lumping them
  redirects their flux into the wrong chemistry;
- rates of reactions consuming a member are scaled by its share; reversible reactions with
  a lumped-away member are split into forward + explicit reverse computed from the original
  thermochemistry (Arrhenius / PLOG; falloff stays reversible);
- groups are added from the most stable shares, with bisection and validation.

Pentanol test (C3Mech 718 -> 430 species after DRGEP + pruning, Zero-RK, 8 synthetic points):
safe settings lumped 4 groups (430 -> 425 species, errors unchanged). Loose criteria
(absolute share deviation, no isomerisation check) reached 414 species but at the edge of the
tolerances, and lumping all 26 candidate groups failed badly (JSR errors 0.5-0.9). After a
good DRGEP reduction, few non-core isomers are interchangeable; reaction pruning removes far
more (3322 -> 2397 reactions here). Lumping adds forward/reverse pairs, so the reaction count
can grow slightly.

## Error-based elimination (sensitivity stage, scope "all")

`sensitivity_stage: {enabled: true, scope: all, max_candidates: 150, batch: true}` goes beyond
the graph threshold: every retained, unprotected species (core species are protected in
selective mode) is removed on its own and ranked by the error it causes (error/tolerance);
those passing alone are then removed together, in ranked order, with bisection to find the
species that block further removal (`batch`). Cost: one run per candidate + ~2 log2(n) runs.

Pentanol concept test (Zero-RK, 8 synthetic points, after DRGEP + selective core):
430 -> 317 species (113 base species removed, 158 runs, ~35 min), 2397 -> 1762 reactions
after pruning. BUT checked on the full synthetic grid (163 points) the 317-species mechanism
failed badly (IDT up to 24 %, JSR log errors up to 0.45). The 430-species one, reduced on
the same 8 points, stayed below 1 % in IDT but also exceeded the JSR tolerance on JSR files
that were not among the targets (up to 0.48). The stage removes exactly what the targets do not need, so the targets must
cover every condition the mechanism will be used at. With few targets use it only on
`scope: borderline`, or rank on a small set and accept on a representative one.

## Without Optima++: the standalone Cantera backend

Set `backend: cantera` in the job (GUI: sidebar, *Simulation backend*; it is saved with the job), or start with
`python3 rapod4.py job.yaml --backend cantera`. Every simulation is then done by Cantera in
`rapod_standalone.py`, in `threads` parallel processes, and every candidate mechanism is built with
Cantera (removed species take their reactions with them; a removed reaction takes its duplicates and
reverse-written copies with it, as in Optima++). The job folder only needs `mechanisms/` and `xml/`.

* Shock tube and RCM ignition delays, JSR outlet concentrations and laminar flame speeds are supported.
  RCM files need their volume histories (`dataPointLink` groups) for the compression; without them the
  given T and p are taken as the compressed state.
* The `solver` setting of the targets is ignored, and `errf` and flame databases are not available.
* The mechanism can be a Chemkin file (converted once with ck2yaml, with the same C3Mech /
  LOWMX simplifications as the analysis copy; flames need the transport file) or a Cantera `.yaml`.
* The final mechanism is written as `.inp` (+ `.tran` for flames) and `.yaml` into `mechanisms/`.
* Checkpoints and `--resume` work as with Optima++; the checkpoints of the two backends are kept apart.

With `backend: auto` (default) the job uses Optima++ when the executable is found and Cantera otherwise.
`--root /path/to/OptimaPP` (or `optima_root:` in the job) makes that folder the working folder, so the job
can be started from anywhere.

## Other settings

- **Error metric.** *relative* suits IDT and flame speed. *log* suits concentrations. *errf* uses the Optima++ E
  value against the detailed results. It is useful when you want "within the experimental uncertainty" as the
  criterion, but it needs σ values (in the XML files or a `SIGMA_FILE`).
- **Tolerance applies per dataset** (maximum over its points). A tighter tolerance on the datasets you trust most
  is legitimate.
- **Sampling.** For RCM and low-T ignition, raise *log-spaced time points* (40 – 60) so that the induction period,
  where the low-T chemistry acts, is well represented. Lower ΔT (5 – 10 K) for slow, mild heat release.
- **Threshold search.** Each step is one full Optima++ run. 10 – 14 steps usually pin the threshold down to a few
  species. Use *Resume* to continue a search with a higher limit.
- **Protected automatically:** target species, keep list, every species in an initial mixture, and the keep rule.
