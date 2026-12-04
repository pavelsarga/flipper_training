import os

os.environ["TORCHDYNAMO_REPRO_LEVEL"] = "4"

import math
from importlib import import_module
from pathlib import Path
from typing import Type

import torch
from lovely_tensors import monkey_patch
from omegaconf import OmegaConf

try:
    import torch._inductor.config
    torch._inductor.config.fallback_random = True
except (AttributeError, ImportError):
    pass
try:
    import torch._dynamo.config
    torch._dynamo.config.cache_size_limit = 128
except (AttributeError, ImportError):
    pass


PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent
ROOT = PACKAGE_ROOT.parent


# Saved run configs (experiments/, logs/) name classes by their import path, so a rename must not
# break them. The sequence policy used to be called "diffusion policy", and the true-diffusion
# (Phase 2) code moved into marv_rl_training.phase_2_diffusion; both old spellings still resolve.
_LEGACY_CLASS_PATHS = {
    "marv_rl_training.policies.diffusion_policy.DiffusionPolicyConfig":
        "marv_rl_training.policies.sequence_policy.SequencePolicyConfig",
    "marv_rl_training.policies.diffusion_dppo.DiffusionPolicyPhase2Config":
        "marv_rl_training.phase_2_diffusion.diffusion_dppo.DiffusionPolicyPhase2Config",
}
# Old module -> new module, for any other class that a config could name from a moved module.
_LEGACY_MODULES = {
    "marv_rl_training.policies.diffusion_policy": "marv_rl_training.policies.sequence_policy",
    "marv_rl_training.policies.diffusion_dppo": "marv_rl_training.phase_2_diffusion.diffusion_dppo",
    "marv_rl_training.policies.diffusion_schedule": "marv_rl_training.phase_2_diffusion.diffusion_schedule",
}


def resolve_class(typename: str) -> Type:
    typename = _LEGACY_CLASS_PATHS.get(typename, typename)
    module, class_name = typename.rsplit(".", 1)
    module = _LEGACY_MODULES.get(module, module)
    return getattr(import_module(module), class_name)


monkey_patch()


OmegaConf.register_new_resolver("add", lambda *args: sum(args))
OmegaConf.register_new_resolver("mul", lambda *args: math.prod(args))
OmegaConf.register_new_resolver("div", lambda a, b: a / b)
OmegaConf.register_new_resolver("intdiv", lambda a, b: a // b)
# Used by the action-chunking configs to derive the macro-step discount from the
# per-control-step one: gae_opts.gamma = ${pow:${control_gamma},${T_a}}.
OmegaConf.register_new_resolver("pow", lambda a, b: a ** b)
OmegaConf.register_new_resolver("cls", resolve_class)
OmegaConf.register_new_resolver("dtype", lambda s: getattr(torch, s))  # get a torch dtype
OmegaConf.register_new_resolver("tensor", lambda s: torch.tensor(s))
