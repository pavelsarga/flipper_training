"""Course namespaces of terrain rotation: runs sharing the terrain assets directory must not collide."""
from types import SimpleNamespace

import pytest

from marv_rl_training.training.terrain_rotation import TerrainRotation


def _make(run_root, terrain="mixed_v3_straight", cfg=None):
    env = SimpleNamespace(_spawn_sampler=object())
    return TerrainRotation(cfg or {"prefix": "rot"}, run_root, terrain, env, start_frames=0, log=lambda *_: None)


@pytest.fixture(autouse=True)
def _job(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "111")


def test_two_runs_get_different_course_names(tmp_path, monkeypatch):
    a = _make(tmp_path / "a")
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    b = _make(tmp_path / "b")
    assert (a._next_name(), b._next_name()) == ("rot111_000", "rot222_000")


def test_local_run_without_slurm_still_gets_a_tag(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID")
    name = _make(tmp_path)._next_name()
    assert name.startswith("rot") and name != "rot_000"


def test_respawn_and_resumed_job_keep_the_namespace(tmp_path, monkeypatch):
    _make(tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "222")  # RESUME_FROM: new job id, copied state directory
    r = _make(tmp_path, terrain="rot111_004")
    assert (r.index, r._next_name()) == (4, "rot111_005")


def test_resume_before_the_first_swap_keeps_the_namespace(tmp_path, monkeypatch):
    _make(tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    assert _make(tmp_path)._next_name() == "rot111_000"


@pytest.mark.parametrize("prefix, terrain, expected", [
    ("rot", "rot_010", "rot_011"),       # runs started before namespace.txt existed
    ("rotv", "rotv_008", "rotv_009"),
    ("rot", "rot987_002", "rot987_003"),  # tagged course, state directory lost
])
def test_starting_on_a_rotated_course_adopts_its_namespace(tmp_path, prefix, terrain, expected):
    assert _make(tmp_path, terrain=terrain, cfg={"prefix": prefix})._next_name() == expected


def test_another_prefix_is_not_adopted(tmp_path):
    r = _make(tmp_path, terrain="rotv_008")
    assert (r.index, r._next_name()) == (-1, "rot111_000")
