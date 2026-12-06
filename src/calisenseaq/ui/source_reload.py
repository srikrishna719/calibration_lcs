"""Reload the calisenseaq package when its source files change under a running app.

Streamlit reruns the entry script on every interaction and reloads changed
modules only inside the entry script's folder. The hosted app's entry file is
``ui/app.py``, while the package lives in ``src/calisenseaq``, outside that
folder. So when Streamlit Community Cloud pulls a new commit into the running
process, the package modules already in ``sys.modules`` stay the old versions,
and new code that imports a name added in the same commit fails with
``ImportError`` until the app is rebooted.

``streamlit_app.py`` calls :func:`drop_changed_modules` before each run and
:func:`record_source_times` after it. Each loaded package module carries the
modification time its source file had when first recorded; if any of those files
has since changed or disappeared, every package module is dropped from
``sys.modules`` so the run imports the current code. When nothing changed, the
cost is one ``stat`` per loaded module.

Modules loaded before this guard existed carry no time, so they are never
treated as changed: a process started before the guard was deployed still needs
one reboot.
"""

from __future__ import annotations

import importlib
import os
import sys
from types import ModuleType
from typing import List, Optional, Tuple

PACKAGE = "calisenseaq"
_STAMP = "__calisenseaq_source_mtime_ns__"


def _package_modules(package: str) -> List[Tuple[str, ModuleType]]:
    prefix = f"{package}."
    return [
        (name, module)
        for name, module in list(sys.modules.items())
        if module is not None and (name == package or name.startswith(prefix))
    ]


def _source_mtime_ns(module: ModuleType) -> Optional[int]:
    """Modification time of the module's source file; ``None`` if it is gone."""
    path = getattr(module, "__file__", None)
    if not path:
        return None
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def record_source_times(package: str = PACKAGE) -> None:
    """Record the source time of every loaded package module not yet recorded."""
    for _, module in _package_modules(package):
        if getattr(module, _STAMP, None) is None and getattr(module, "__file__", None):
            mtime = _source_mtime_ns(module)
            if mtime is not None:
                setattr(module, _STAMP, mtime)


def drop_changed_modules(package: str = PACKAGE) -> bool:
    """Drop every loaded package module if any recorded source file changed.

    Returns ``True`` when modules were dropped. All of them go, not just the
    changed ones, because unchanged modules hold references to names in the
    changed ones.
    """
    modules = _package_modules(package)
    changed = False
    for _, module in modules:
        recorded = getattr(module, _STAMP, None)
        if recorded is not None and _source_mtime_ns(module) != recorded:
            changed = True
            break
    if not changed:
        return False
    for name, _ in modules:
        sys.modules.pop(name, None)
    importlib.invalidate_caches()
    return True
