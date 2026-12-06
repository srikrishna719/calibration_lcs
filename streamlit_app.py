"""Streamlit entry point for a source checkout and for Streamlit Community Cloud.

    streamlit run streamlit_app.py

The app itself is ``calisenseaq/ui/app.py`` inside the package. Streamlit Cloud
installs requirements.txt but not the package, so ``src`` is put on the import
path when ``calisenseaq`` is not installed; with ``pip install .`` it is already
importable and nothing is changed.
"""

import importlib.util
import runpy
import sys
from pathlib import Path

if importlib.util.find_spec("calisenseaq") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

runpy.run_module("calisenseaq.ui.app", run_name="__main__")
