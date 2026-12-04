#!/usr/bin/env bash
# Optima++ Linux setup check - run from the OptimaPP root folder:
#   cd <your OptimaPP folder> && bash linux_setup_check.sh
cd "$(dirname "$0")"
ok()   { echo "  [OK]   $*"; }
bad()  { echo "  [MISS] $*"; }

echo "== Drive mount (must not be noexec) =="
opts=$(findmnt -no OPTIONS -T . 2>/dev/null)
echo "  $opts"
[[ "$opts" == *noexec* ]] && bad "mounted noexec - binaries will not run (remount with exec, or add to /etc/fstab)" || ok "exec allowed"

echo "== Optima++ binaries =="
for f in bin/Release/OptimaPP GUI/bin/optimapp; do
  if [ -x "$f" ]; then ok "$f"; else bad "$f not executable (chmod +x $f)"; fi
done
missing=$(ldd bin/Release/OptimaPP 2>/dev/null | grep "not found")
[ -z "$missing" ] && ok "OptimaPP libraries resolve" || { bad "OptimaPP missing libs:"; echo "$missing"; }

echo "== OpenSMOKE++ (solver OS) =="
chmod +x executables/opensmoke/*.sh 2>/dev/null
export LD_LIBRARY_PATH="$PWD/executables/opensmoke/lib:$LD_LIBRARY_PATH"
m=$(ldd executables/opensmoke/OpenSMOKEpp_BatchReactor.sh 2>/dev/null | grep "not found")
[ -z "$m" ] && ok "BatchReactor libraries resolve (with bundled lib/)" || { bad "BatchReactor missing libs:"; echo "$m"; }

echo "== Python / Cantera (rapod4, ck2yaml, CNT solver) =="
python3 -c "import cantera, yaml, numpy; print('  [OK]   cantera', cantera.__version__)" 2>/dev/null \
  || bad "python3 cantera/yaml/numpy (pip install --user cantera pyyaml numpy)"
python3 -c "import streamlit" 2>/dev/null && ok "streamlit (rapod_gui.py)" || bad "streamlit (pip install --user streamlit) - only for rapod_gui.py"

echo "== Zero-RK (solver ZRK) =="
chmod +x executables/zero-rk/*.x executables/*.py 2>/dev/null
for x in constVolumeWSR.x constVolumePSR.x variable_volume.x premixed_unsteady_flame_solver.x premixed_steady_flame_solver.x lewisGenerator.x; do
  if [ -x "executables/zero-rk/$x" ]; then
    "executables/zero-rk/$x" >/dev/null 2>&1 </dev/null; rc=$?
    [ $rc -lt 126 ] && ok "$x runs" || bad "$x cannot execute (rc=$rc)"
  else bad "executables/zero-rk/$x missing"; fi
done
grep -q ZRK_PATH settings/solverSettings.yml 2>/dev/null && ok "ZRK_PATH set in settings/solverSettings.yml" || bad "settings/solverSettings.yml without ZRK_PATH"
python3 -c "import numpy, yaml" 2>/dev/null && ok "python3 numpy + yaml (flame speeds)" || bad "python3 numpy/yaml (pip install --user numpy pyyaml) - needed for flame speeds"
echo "  Zero-RK test:  ./bin/Release/OptimaPP tests/inputs/mechtest/MechTest_ZRK_IDT"

echo "== Other tools =="
for t in perl gcc cmake; do command -v $t >/dev/null && ok "$t" || bad "$t"; done
[ -e executables/FlameMan ] && ok "FlameMaster" || echo "  [--]   FlameMaster not installed (only needed for solver FM)"

echo "== Quick run test (OpenSMOKE, ~1 min) =="
echo "  ./bin/Release/OptimaPP job11.opp     # your old pentanol MECHTEST"
