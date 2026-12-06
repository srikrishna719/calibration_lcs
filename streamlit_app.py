"""Streamlit entry point for a source checkout and for Streamlit Community Cloud.

    streamlit run streamlit_app.py

The app itself is ``calisenseaq/ui/app.py`` inside the package. Streamlit Cloud
installs requirements.txt but not the package, so ``src`` is put on the import
path when ``calisenseaq`` is not installed; with ``pip install .`` it is already
importable and nothing is changed.

Streamlit reruns this script on every interaction but keeps the package modules
loaded. When a deploy changes their source files, the guard drops them so the
run imports the current code; see ``calisenseaq/ui/source_reload.py``.
"""

import importlib.util
import runpy
import sys
from pathlib import Path

if importlib.util.find_spec("calisenseaq") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from calisenseaq.ui.source_reload import drop_changed_modules, record_source_times  # noqa: E402

drop_changed_modules()
try:
    runpy.run_module("calisenseaq.ui.app", run_name="__main__")
finally:
    record_source_times()
