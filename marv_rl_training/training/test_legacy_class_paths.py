"""Saved run configs written before the diffusion -> sequence rename must still load.

    PYTHONPATH=src/flipper_training:src/FTR-Benchmark python -m pytest src/flipper_training/marv_rl_training/training/test_legacy_class_paths.py
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import marv_rl_training  # noqa: F401, E402  (registers the ${cls:...} resolver)
from omegaconf import OmegaConf  # noqa: E402

from marv_rl_training.phase_2_diffusion.diffusion_dppo import DiffusionPolicyPhase2Config  # noqa: E402
from marv_rl_training.policies.sequence_policy import SequencePolicyConfig  # noqa: E402


def _resolve(path: str):
    return OmegaConf.to_container(OmegaConf.create({"policy_config": "${cls:%s}" % path}), resolve=True)["policy_config"]


def test_old_diffusion_policy_config_path_resolves_to_sequence_policy_config():
    assert _resolve("marv_rl_training.policies.diffusion_policy.DiffusionPolicyConfig") is SequencePolicyConfig


def test_old_phase2_config_path_resolves_to_phase_2_diffusion_package():
    assert _resolve("marv_rl_training.policies.diffusion_dppo.DiffusionPolicyPhase2Config") is DiffusionPolicyPhase2Config


def test_old_module_path_resolves_other_classes_too():
    assert _resolve("marv_rl_training.policies.diffusion_policy.ConditionalUnet1D").__name__ == "ConditionalUnet1D"
    assert _resolve("marv_rl_training.policies.diffusion_schedule.DiffusionSchedule").__name__ == "DiffusionSchedule"


def test_new_paths_resolve_directly():
    assert _resolve("marv_rl_training.policies.sequence_policy.SequencePolicyConfig") is SequencePolicyConfig
    assert _resolve("marv_rl_training.phase_2_diffusion.diffusion_dppo.DiffusionPolicyPhase2Config") is DiffusionPolicyPhase2Config
