#!/usr/bin/env python3
"""
gui_diag.py - finds out why rapod_gui.py loads slowly or forever.

Run it in the Optima++ folder:   python3 gui_diag.py
It times the imports and runs the GUI script once WITHOUT a browser. If a step takes
longer than 15 s, the Python stack of that moment is printed (it shows what is stuck).
Paste the whole output into the chat.
"""
import faulthandler
import importlib
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
faulthandler.dump_traceback_later(15, repeat=True, file=sys.stdout)   # stack every 15 s while stuck

print(f"python {platform.python_version()}  on {platform.platform()}")
print(f"folder {HERE}")
t00 = time.time()


def step(label, fn):
    t = time.time()
    print(f"... {label}", flush=True)
    try:
        r = fn()
        print(f"    ok  {time.time() - t:6.1f} s", flush=True)
        return r
    except BaseException as e:                       # noqa: BLE001
        print(f"    FAILED after {time.time() - t:.1f} s: {type(e).__name__}: {str(e)[:200]}", flush=True)


for mod in ("numpy", "pandas", "yaml", "scipy", "sklearn", "cantera", "streamlit"):
    m = step(f"import {mod}", lambda mod=mod: importlib.import_module(mod))
    if m is not None and hasattr(m, "__version__"):
        print(f"    version {m.__version__}")

step("import rapod4", lambda: importlib.import_module("rapod4"))
step("import datared_xml (needs scikit-learn)", lambda: importlib.import_module("datared_xml"))
step("list folder (disk speed)", lambda: len(list(HERE.glob("*"))))
step("list xml/ (24 files) and parse them",
     lambda: [__import__("rapod4").count_points(str(p)) for p in (HERE / "xml").glob("*.xml")])
mech = HERE / "mechanisms" / "C3Mech401_nC5OH_s718_A_cantera.inp"
if mech.exists():
    step("read the 1.6 MB mechanism", lambda: len(mech.read_text(errors="replace")))
last = HERE / "rapod_gui_last.yaml"
print(f"rapod_gui_last.yaml present: {last.exists()}")

try:
    from streamlit.testing.v1 import AppTest
    print("... running rapod_gui.py headless (first run)", flush=True)
    for i in (1, 2):
        t = time.time()
        at = AppTest.from_file(str(HERE / "rapod_gui.py"), default_timeout=300)
        if i == 1:
            at.session_state["root"] = str(HERE)
        at.run()
        print(f"    run {i}: {time.time() - t:.1f} s, exceptions: {[str(e.value)[:150] for e in at.exception]}",
              flush=True)
except ImportError:
    print("streamlit.testing is not available in this Streamlit version (needs >= 1.28)")
faulthandler.cancel_dump_traceback_later()
print(f"total {time.time() - t00:.1f} s")
print("If the headless runs are fast, the script is fine and the delay is in the browser/Streamlit "
      "connection: start with  streamlit run rapod_gui.py --server.fileWatcherType none "
      "--server.address 127.0.0.1")
