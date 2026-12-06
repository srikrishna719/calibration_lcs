"""The guard that reloads the package after a deploy changes its source files.

Each test builds a throwaway package in a temporary directory, so the real
``calisenseaq`` modules loaded by the rest of the suite are never dropped.
"""

from __future__ import annotations

import importlib
import os
import sys

import pytest

from calisenseaq.ui.source_reload import drop_changed_modules, record_source_times

PKG = "reloadguard_fixture_pkg"


@pytest.fixture
def package(tmp_path, monkeypatch):
    root = tmp_path / PKG
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "core.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    yield root
    for name in [n for n in sys.modules if n == PKG or n.startswith(f"{PKG}.")]:
        del sys.modules[name]


def _bump_mtime(path):
    stat = os.stat(path)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))


def test_unchanged_sources_keep_the_loaded_modules(package):
    core = importlib.import_module(f"{PKG}.core")
    record_source_times(PKG)
    assert drop_changed_modules(PKG) is False
    assert sys.modules[f"{PKG}.core"] is core


def test_a_changed_source_reloads_the_whole_package(package):
    importlib.import_module(f"{PKG}.core")
    record_source_times(PKG)

    (package / "core.py").write_text("VALUE = 1\nADDED = 2\n")
    _bump_mtime(package / "core.py")

    assert drop_changed_modules(PKG) is True
    assert PKG not in sys.modules and f"{PKG}.core" not in sys.modules
    assert importlib.import_module(f"{PKG}.core").ADDED == 2


def test_a_deleted_source_counts_as_changed(package):
    importlib.import_module(f"{PKG}.core")
    record_source_times(PKG)
    (package / "core.py").unlink()
    assert drop_changed_modules(PKG) is True


def test_modules_without_a_recorded_time_are_left_alone(package):
    # A process started before the guard existed: nothing was recorded, so
    # nothing can be judged stale.
    core = importlib.import_module(f"{PKG}.core")
    _bump_mtime(package / "core.py")
    assert drop_changed_modules(PKG) is False
    assert sys.modules[f"{PKG}.core"] is core


def test_recording_keeps_the_first_time_seen(package):
    importlib.import_module(f"{PKG}.core")
    record_source_times(PKG)
    _bump_mtime(package / "core.py")
    record_source_times(PKG)  # must not overwrite, or the change would be missed
    assert drop_changed_modules(PKG) is True


def test_other_packages_are_untouched(package):
    importlib.import_module(f"{PKG}.core")
    record_source_times(PKG)
    _bump_mtime(package / "core.py")
    drop_changed_modules(PKG)
    assert "calisenseaq.ui.source_reload" in sys.modules
