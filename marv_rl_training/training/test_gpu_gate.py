"""GPU overlap gate for the holdout validation — pure Python, no GPU needed.

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest src/flipper_training/marv_rl_training/training/test_gpu_gate.py
"""

import json

from marv_rl_training.training import gpu_gate as gg


def test_parse_compute_apps_reads_pid_and_mib_and_skips_noise():
    text = "2537186, 9710\n3362103, 30 MiB\nnot a line\n, \n"
    assert gg.parse_compute_apps(text) == {2537186: 9710, 3362103: 30}


def test_parse_total_mib():
    assert gg.parse_total_mib("40960\n") == 40960
    assert gg.parse_total_mib("") is None


def _gate(tmp_path, monkeypatch, total=39 * 1024, procs=None, state=None):
    g = gg.GpuGate(tmp_path / "gpu_gate.json" if state is None else state)
    monkeypatch.setattr(g, "gpu_total_mib", lambda: total)
    monkeypatch.setattr(g, "process_mib", lambda pid: (procs or {}).get(pid))
    return g


def test_overlap_when_train_plus_val_plus_margin_fits(tmp_path, monkeypatch):
    g = _gate(tmp_path, monkeypatch, procs={1: 24 * 1024})
    assert g.can_overlap(1) is True                       # 24 + 10 + 1.5 GiB < 39 GiB


def test_blocking_when_it_would_not_fit(tmp_path, monkeypatch):
    g = _gate(tmp_path, monkeypatch, procs={1: 28 * 1024})
    assert g.can_overlap(1) is False                      # 28 + 10 + 1.5 > 39


def test_unknown_gpu_state_means_blocking(tmp_path, monkeypatch):
    g = _gate(tmp_path, monkeypatch, total=None, procs={1: 1024})
    assert g.can_overlap(1) is False
    g2 = _gate(tmp_path, monkeypatch, procs={})           # our pid not listed: cannot prove the fit
    assert g2.can_overlap(1) is False


def test_measured_validation_peak_updates_the_estimate_and_persists(tmp_path, monkeypatch):
    state = tmp_path / "gpu_gate.json"
    g = _gate(tmp_path, monkeypatch, procs={2: 12000, 1: 20 * 1024}, state=state)
    g.observe_val(2)
    g.finish_val()
    assert g.val_estimate_mib == 12000
    assert json.loads(state.read_text())["val_estimate_mib"] == 12000
    g2 = gg.GpuGate(state)                                # a later attempt starts from it
    assert g2.val_estimate_mib == 12000


def test_small_measured_peak_is_floored(tmp_path, monkeypatch):
    g = _gate(tmp_path, monkeypatch, procs={2: 500}, state=tmp_path / "s.json")
    g.observe_val(2)
    g.finish_val()
    assert g.val_estimate_mib == 4096


def test_corrupt_state_falls_back_to_default(tmp_path):
    state = tmp_path / "gpu_gate.json"
    state.write_text("{not json")
    assert gg.GpuGate(state).val_estimate_mib == gg.DEFAULT_VAL_MIB


def test_train_peak_is_the_maximum_seen(tmp_path, monkeypatch):
    seen = iter([20000, 28000, 25000])
    g = _gate(tmp_path, monkeypatch, state=tmp_path / "s.json")
    monkeypatch.setattr(g, "process_mib", lambda pid: next(seen))
    for _ in range(3):
        g.observe_train(1)
    assert g.train_peak_mib == 28000
