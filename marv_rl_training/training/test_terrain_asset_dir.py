"""terrain_rotation: the course generator writes to $FTR_TERRAIN_DIR when set (shared courses)."""
import os
from pathlib import Path

from marv_rl_training.training.terrain_assets import terrain_assets_dir
from marv_rl_training.training.terrain_rotation import _asset_dir, WS_ROOT

FALLBACK = WS_ROOT / "src" / "FTR-Benchmark" / "ftr_envs" / "assets" / "terrain"


def test_env_dir_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("FTR_TERRAIN_DIR", str(tmp_path))
    assert terrain_assets_dir() == tmp_path
    assert _asset_dir() == tmp_path


def test_missing_env_dir_falls_back_to_package_tree(monkeypatch):
    monkeypatch.setenv("FTR_TERRAIN_DIR", "/nonexistent/no/such/dir")
    assert _asset_dir() == FALLBACK


def test_unset_resolves_something(monkeypatch):
    monkeypatch.delenv("FTR_TERRAIN_DIR", raising=False)
    d = _asset_dir()
    assert d == FALLBACK or (d is not None and d.is_dir())
