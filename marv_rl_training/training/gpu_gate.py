"""Overlap gate for the holdout validation eval on the training GPU.

The trainer launches ``eval_sequence.py`` as a subprocess while training keeps going. Both
processes share one card: on the RCI A100-40GB the training process holds about 30 GB (about
20 GB of PyTorch allocations plus Isaac / PhysX), the validation about 9.5 GB, and the sum
reached the card's 39.4 GB limit (``CUDA out of memory``, respawn code 75, twice a day on
the rotation runs).

This module decides, at each validation launch, whether the two can overlap safely:

    train_peak + val_estimate + margin <= card_total   -> overlap (as before)
    otherwise                                          -> run the validation alone, blocking
                                                          training until it has finished

Both numbers are measured, not assumed: the training process's own GPU memory is read from
``nvidia-smi`` by PID, and the validation's peak is sampled the same way while it runs and
persisted in the job directory, so a later attempt starts from what was seen before.

``nvidia-smi`` unavailable or unreadable means the gate cannot prove the overlap is safe, so
it answers "no": the cost is a blocking eval, never a crash.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

DEFAULT_VAL_MIB = 10240   # ~9.5 GB seen on the rotation runs; used until a peak is measured
DEFAULT_MARGIN_MIB = 1536  # headroom for fragmentation and transient allocations
DEFAULT_TRAIN_GROWTH_MIB = 2560  # the training process keeps allocating after the sample was taken
                                 # (measured: 28.3 GiB at launch -> 30.1 GiB during the overlap)


def parse_compute_apps(text: str) -> dict[int, int]:
    """``nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits`` -> {pid: MiB}."""
    out: dict[int, int] = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        mib = re.match(r"\s*(\d+(?:\.\d+)?)", parts[1])  # "9710" or "9710 MiB"
        if mib:
            out[int(parts[0])] = int(float(mib.group(1)))
    return out


def parse_total_mib(text: str) -> int | None:
    """``nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits`` (first GPU) -> MiB."""
    for line in text.splitlines():
        line = line.strip()
        if line.replace(".", "", 1).isdigit():
            return int(float(line))
    return None


def _run(args: list[str]) -> str | None:
    try:
        res = subprocess.run(args, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout


class GpuGate:
    def __init__(self, state_path: Path | None = None, *, gpu_index: int = 0,
                 margin_mib: int = DEFAULT_MARGIN_MIB, default_val_mib: int = DEFAULT_VAL_MIB,
                 train_growth_mib: int = DEFAULT_TRAIN_GROWTH_MIB):
        self.state_path = Path(state_path) if state_path else None
        self.gpu_index = int(gpu_index)
        self.margin_mib = int(margin_mib)
        self.train_growth_mib = int(train_growth_mib)
        self.train_peak_mib = 0
        self.val_peak_mib = 0
        self.val_estimate_mib = default_val_mib
        self.decisions: list[dict] = []
        self._load()

    # -- persistence (job directory: shared by every attempt of the job) ------------------
    def _load(self) -> None:
        if self.state_path is None or not self.state_path.is_file():
            return
        try:
            state = json.loads(self.state_path.read_text())
            self.val_estimate_mib = int(state.get("val_estimate_mib", self.val_estimate_mib))
        except (OSError, ValueError, TypeError):
            pass  # a corrupt state file must not stop training: fall back to the default

    def _save(self) -> None:
        if self.state_path is None:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps({"val_estimate_mib": self.val_estimate_mib}, indent=2) + "\n")
        except OSError:
            pass

    # -- measurement ----------------------------------------------------------------------
    def gpu_total_mib(self) -> int | None:
        out = _run(["nvidia-smi", f"--id={self.gpu_index}", "--query-gpu=memory.total",
                    "--format=csv,noheader,nounits"])
        return None if out is None else parse_total_mib(out)

    def process_mib(self, pid: int) -> int | None:
        out = _run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"])
        if out is None:
            return None
        return parse_compute_apps(out).get(int(pid))

    def observe_train(self, pid: int) -> None:
        mib = self.process_mib(pid)
        if mib is not None:
            self.train_peak_mib = max(self.train_peak_mib, mib)

    def observe_val(self, pid: int) -> None:
        mib = self.process_mib(pid)
        if mib is not None and mib > self.val_peak_mib:
            self.val_peak_mib = mib

    def finish_val(self, ok: bool = True) -> None:
        """A validation has finished. Only a *successful* one may update the estimate: a
        validation that OOMed or was killed never reports its real footprint (its samples are
        partial), so adopting them made the gate MORE optimistic after every failure — the
        exact loop that produced the 2026-12-05 OOM chain. A failed validation keeps the
        current estimate; the measured peak of a successful one becomes it (never below a
        small floor, so one unusually quiet sample cannot make the gate optimistic either)."""
        if ok and self.val_peak_mib > 0:
            self.val_estimate_mib = max(int(self.val_peak_mib), 4096)
            self._save()
        self.val_peak_mib = 0

    # -- decision -------------------------------------------------------------------------
    def can_overlap(self, train_pid: int, total_mib: int | None = None) -> bool:
        """``total_mib`` is the *usable* capacity — pass ``torch.cuda.mem_get_info()[1] >> 20``,
        NOT the nvidia-smi figure: on the A100-40GB nvidia-smi says 40960 MiB while PyTorch can
        only address 39.38 GiB (40326 MiB); the 634 MiB gap alone flipped real OOMs into
        "overlap OK". Falls back to nvidia-smi when not given."""
        self.observe_train(train_pid)
        total = total_mib if total_mib is not None else self.gpu_total_mib()
        need = self.train_peak_mib + self.train_growth_mib + self.val_estimate_mib + self.margin_mib
        ok = total is not None and self.train_peak_mib > 0 and need <= total
        self.decisions.append({"overlap": ok, "train_mib": self.train_peak_mib,
                               "val_mib": self.val_estimate_mib, "total_mib": total, "need_mib": need})
        return ok
