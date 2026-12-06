"""Compatibility entry point for the existing Streamlit Cloud deployment.

The deployed app (calibration-lcs.streamlit.app) was created with ``ui/app.py``
as its main file, and Streamlit Cloud cannot change that without redeploying.
The application itself now lives in ``src/calisenseaq/ui/app.py``; this file
just runs the root ``streamlit_app.py``. Use ``streamlit run streamlit_app.py``
locally. Safe to delete once the deployment points at ``streamlit_app.py``.
"""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"), run_name="__main__")
