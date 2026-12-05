# ============================================================
# BLOCK 1 — AppLauncher MUST be initialised before any omni.* imports
# ============================================================
import argparse
from omni.isaac.lab.app import AppLauncher
import optuna

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train a receding-horizon (action-chunking) policy inside FTR-Benchmark (Isaac Sim)"
    )
    parser.add_argument("--config", type=str, required=True, help="Path to a sequence-policy config yaml")
    parser.add_argument("--num_envs", type=int, default=None, help="Override num_robots in config")
    parser.add_argument("--terrain", type=str, default=None, help="Override terrain in config")
    parser.add_argument("--task", type=str, default=None, help="Override task in config (e.g. Marv-Crossing-Direct-v0)")
    parser.add_argument("--play", type=str, default=None, metavar="RUN_DIR",
                        help="Visualise a trained policy instead of training. "
                             "Pass the run directory (e.g. runs/ppo/ftr_ppo_crossing_2026-…). "
                             "Loads policy_final.pth + vecnorm_final.pth from <RUN_DIR>/weights/.")
    AppLauncher.add_app_launcher_args(parser)
    args, unknown_args = parser.parse_known_args()

    # AppLauncher processes some flags (e.g. --gpu) from sys.argv directly without
    # removing them from unknown_args, so they leak into OmegaConf overrides and crash.
    # Strip any --flag / value pairs that are not OmegaConf key=value overrides.
    _filtered, _skip = [], False
    for _a in unknown_args:
        if _skip:
            _skip = False
            continue
        if _a.startswith("--") and "=" not in _a:
            _skip = True  # also drop the following positional value
            continue
        _filtered.append(_a)
    unknown_args = _filtered

    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    # Force-exit on ANY uncaught exception, from here on.
    #
    # The try/except around trainer.train() lower down covers only training. It does not
    # cover the module-level imports in BLOCK 2, which run after Isaac has already started —
    # and an exception there hangs exactly as a training crash does, because the interpreter
    # falls into a normal shutdown and Isaac's atexit handlers deadlock. Observed: job
    # 11498701 died instantly on a ModuleNotFoundError and then sat on a GPU for its full
    # 30-minute walltime.
    #
    # sys.excepthook runs before interpreter shutdown, so os._exit here bypasses atexit for
    # every uncaught exception regardless of where it was raised.
    import sys as _sys

    def _force_exit_on_uncaught(exc_type, exc, tb):
        import os as _os
        import traceback as _tb

        _tb.print_exception(exc_type, exc, tb)
        _sys.stdout.flush()
        _sys.stderr.flush()
        _os._exit(1)

    _sys.excepthook = _force_exit_on_uncaught

# ============================================================
# BLOCK 2 — All other imports (Isaac Sim is now running)
# ============================================================
import ctypes
import json
import contextlib
import math
import os
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from omegaconf import DictConfig

import torch
from omegaconf import OmegaConf
from torchrl.collectors import SyncDataCollector
from torchrl.data import LazyTensorStorage, SamplerWithoutReplacement, TensorDictReplayBuffer
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import ActorValueOperator
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
from tqdm import tqdm

import gymnasium

from marv_rl_training.training.env_setup import build_ftr_gym_env, import_ftr_tasks, require_cuda

import marv_rl_training  # registers OmegaConf resolvers
from torchrl.envs import CatFrames

from marv_rl_training.environment.chunked_env import ActionChunkEnv
from marv_rl_training.policies.chunk_ppo_loss import PrefixMaskedClipPPOLoss, per_dim_tanh_normal
from marv_rl_training.environment.ftr_env_adapter import OBS_KEY, FtrTorchRLEnv
from marv_rl_training.training.common import make_transformed_env
from marv_rl_training.training.env_type_registry import default_num_env_types
from marv_rl_training.training.trainer_common import (
    collector_opts,
    is_unrecoverable_gpu_error,
    is_wandb_transport_error,
    reconcile_resumed_lrs,
)
from marv_rl_training.training.eval_data import (
    aggregate_per_env,
    aggregate_per_spot,
    load_env_type_names,
    run_tracked_rollout,
    save_per_spot_csv,
)
from marv_rl_training.utils.cfg_schedulers import SlowStartCoefScheduler, SRGatedCoefScheduler, _make_cfg_scheduler
from marv_rl_training.utils.logutils import RunLogger, get_terminal_logger
from marv_rl_training.training.terrain_rotation import ROTATE_EXIT_CODE, TerrainRotation
from marv_rl_training.training.gpu_gate import GpuGate
from marv_rl_training.utils.torch_utils import seed_all, set_device




# ============================================================
# BLOCK 3 — Reward analysis helpers
# ============================================================

_REWARD_ANALYSIS_EXCLUDE = frozenset({
    "rew/total_reward",
    "rew/success_reward_value",
    "rew/fail_reward_value",
    "rew/success_rate_step",
    "rew/fail_rate_step",
    "rew/step_penalty",
})


def _compute_reward_grad_stats(
    flat: "torch.Tensor",
    reward_series: dict[str, list[float]],
    time_steps_per_batch: int,
    execution_horizon: int = 1,
) -> dict[str, float]:
    """Compute per-component variance decomposition and gradient contribution.

    **Variance decomposition** — ``Cov(R_i, R_total) / Var(R_total)``
    Each component's share of total reward variance; values sum to ~1 across
    all components (may be negative when a component is anti-correlated with
    the total reward).

    **Gradient contribution** — ``Cov(R_i, A) / Σ_j |Cov(R_j, A)|``
    Each component's correlation with the GAE advantage that drives policy
    updates; absolute values sum to 1.

    Both statistics use per-step mean time-series (T values = time_steps_per_batch,
    each value being the mean over the healthy env population for that step).

    Args:
        flat: Reshaped rollout tensordict of shape ``(N_clean * T,)``.
        reward_series: Per-CONTROL-step scalar series from
            ``FtrTorchRLEnv.peek_reward_series()`` — NOT yet cleared. Under action chunking
            this is T * T_a long while the rollout is T macro steps, so it is averaged down
            in blocks of T_a before being correlated. Slicing it as ``series[-T:]`` (what
            the un-chunked trainer does) would silently line the last T control steps up
            against all T macro steps and produce meaningless correlations.
        time_steps_per_batch: Number of macro steps T collected per iteration.
        execution_horizon: T_a — control steps per macro step.

    Returns:
        Dict with keys ``var_decomp/{component}`` and ``grad_contrib/{component}``.
        Empty dict if total reward has near-zero variance or no valid components.
    """
    T = time_steps_per_batch
    T_a = max(1, execution_horizon)
    N_clean = flat.shape[0] // T

    # Per-step mean total reward and advantage over healthy envs: (T,)
    r_total = flat[("next", "reward")].squeeze(-1).reshape(N_clean, T).mean(0)
    adv = flat["advantage"].squeeze(-1).reshape(N_clean, T).mean(0)

    r_total_c = r_total - r_total.mean()
    adv_c = adv - adv.mean()
    var_total = (r_total_c ** 2).mean()

    if var_total < 1e-8:
        return {}

    var_decomp_log: dict[str, float] = {}
    cov_with_adv: dict[str, float] = {}

    for key, series in reward_series.items():
        if key in _REWARD_ANALYSIS_EXCLUDE or not key.startswith("rew/"):
            continue
        if len(series) < T * T_a:
            continue
        r_i = torch.tensor(series[-T * T_a :], dtype=torch.float32, device=r_total.device)
        if T_a > 1:
            r_i = r_i.reshape(T, T_a).mean(dim=1)  # control steps -> macro steps
        # Skip zero-variance components (e.g. disabled penalties).
        if r_i.std() < 1e-6:
            continue
        r_i_c = r_i - r_i.mean()
        short_key = key[4:]  # strip "rew/" prefix

        cov_total = (r_i_c * r_total_c).mean()
        var_decomp_log[f"var_decomp/{short_key}"] = (cov_total / var_total).item()

        cov_adv = (r_i_c * adv_c).mean()
        cov_with_adv[f"grad_contrib/{short_key}"] = cov_adv.item()

    # Normalise gradient contribution so absolute values sum to 1
    total_abs = sum(abs(v) for v in cov_with_adv.values())
    if total_abs > 1e-8:
        cov_with_adv = {k: v / total_abs for k, v in cov_with_adv.items()}

    return {**var_decomp_log, **cov_with_adv}


def _is_phase2_diffusion_actor(actor) -> bool:
    """True for the Phase 2 DDIM actor. Looked up without importing phase_2_diffusion: the
    sequence-policy path must never pull that package in, and an actor of a class that was
    never imported cannot exist, so an unloaded module means "no"."""
    mod = sys.modules.get("marv_rl_training.phase_2_diffusion.diffusion_dppo")
    return mod is not None and isinstance(actor, mod.DiffusionChunkActor)


# ============================================================
# BLOCK 4 — Config dataclass for FTR-specific PPO training
# ============================================================

@dataclass
class FtrSequenceConfig:
    """Config for the receding-horizon (action-chunking) PPO trainer.

    Identical to FtrPPOConfig except for the four horizon/discount fields below. Kept as a
    separate dataclass on purpose: pointing train_ftr.py at a sequence-policy config (or vice
    versa) must fail loudly at parse time rather than train something subtly different.
    """

    # --- Receding-horizon fields (see docs/sequence_policy/01_action_chunking.md) ---
    # prediction_horizon (T_p): length of the action trajectory the policy emits.
    # execution_horizon (T_a): how many of those steps are executed before re-planning.
    # history_len (T_o): number of observation frames CatFrames stacks for the encoder.
    # control_gamma: the PER-CONTROL-STEP discount. gae_opts.gamma must be the MACRO
    #   discount control_gamma ** T_a, and env_cfg_overrides.shaping_gamma must stay on
    #   control_gamma — the config derives the former with ${pow:${control_gamma},${T_a}}.

    name: str
    comment: str
    seed: int
    device: str
    training_dtype: torch.dtype
    num_robots: int                    # number of parallel Isaac Sim envs
    task: str                          # gymnasium task ID
    terrain: str                       # FTR terrain name
    total_frames: int
    time_steps_per_batch: int          # steps collected per env per PPO iteration
    epochs_per_batch: int
    frames_per_sub_batch: int
    eval_and_save_every: int
    eval_repeats: int                   # rollouts averaged per mid-training eval checkpoint
    eval_repeats_after_training: int
    max_grad_norm: float
    clip_grad_norm_p: int | str
    optimizer: type
    optimizer_opts: dict[str, Any]
    scheduler: type
    scheduler_opts: dict[str, Any]
    gae_opts: dict[str, Any]
    ppo_opts: dict[str, Any]
    data_collector_opts: dict[str, Any]
    policy_config: type
    policy_opts: dict[str, Any]
    vecnorm_opts: dict[str, Any]
    vecnorm_on_reward: bool
    ftr_obs_encoder_opts: dict[str, Any]
    prediction_horizon: int
    execution_horizon: int
    history_len: int
    control_gamma: float
    # Stop an iteration's epoch loop early once the policy has drifted this far from the
    # rollout policy (mean kl_approx over an epoch). None = disabled.
    #
    # This exists because "how many updates per iteration" has been the dominant failure
    # mode of this trainer, and tuning epochs_per_batch by hand got it wrong twice: ep=5
    # diverged fast (clip_fraction 0.66 by iteration 6), and ep=3 looked stable for seven
    # iterations and then climbed steadily to 0.44. A fixed epoch count cannot adapt as the
    # policy sharpens — log-prob sensitivity grows as scale falls, so the same number of
    # updates moves the policy further later in training. target_kl bounds the drift
    # directly instead of proxying it through an epoch count.
    target_kl: float | None = None
    # --- What to do with the T_p - T_a unexecuted steps of each chunk -------------------
    # By default ClipPPOLoss scores the likelihood ratio of the WHOLE chunk, so the tail is
    # a zero-signal, full-variance part of the ratio (see policies/chunk_ppo_loss.py).
    # logprob_prefix_only: ratio and entropy over the executed prefix only.
    # execution_horizon_random: execute a RANDOM prefix length per macro step during
    #   collection, drawn from a discretised Gaussian on {1..T_p} centred on
    #   execution_horizon with std execution_horizon_std (None = T_p - T_a); eval keeps T_a.
    #   Every chunk position then gets real return. Implies logprob_prefix_only; GAE uses
    #   control_gamma ** exec_len per transition (gae_opts.gamma is ignored, lmbda is kept).
    # tail_consistency_coef: weight of the auxiliary loss regressing the unexecuted tail of
    #   chunk t onto the mean action of chunk t+1 for the same control steps (stop-grad,
    #   rollout-time plan). 0 = off. Implies logprob_prefix_only so the tail has one loss.
    logprob_prefix_only: bool = False
    execution_horizon_random: bool = False
    execution_horizon_std: float | None = None
    tail_consistency_coef: float = 0.0
    save_weights_every: int = 0  # 0 = same as eval_and_save_every
    max_eval_steps: int = 0  # 0 = auto: 2 × max_episode_length derived from sim_dt
    # Per-env-type breakdown of mid-training eval success rate — logged to wandb under the
    # "eval_per_env" category. Per-(env-type, depth-col) "spot" breakdown is written to a
    # local CSV only (eval_per_spot.csv in the run directory), never sent to wandb.
    # None = looked up from the terrain's registered layout (env_type_registry.py).
    eval_num_env_types: int | None = None
    eval_env_names_yaml: str | None = None
    use_wandb: bool = False
    use_tensorboard: bool = False
    policy_weights_path: str | None = None
    vecnorm_weights_path: str | None = None
    extra_env_transforms: list = field(default_factory=list)
    # Env config overrides applied via setattr before env creation
    env_cfg_overrides: dict = field(default_factory=dict)
    # Scheduler for step_penalty — anneals the per-step penalty over training.
    # type: 'linear' or 'exponential'. Keys: start_factor, end_factor, total_iters.
    # null = disabled (step_penalty stays constant).
    step_penalty_scheduler: dict | None = None
    # Scheduler for action_bonus_coef — anneals movement bonus over training.
    # type: 'linear' or 'exponential'. Keys: start_factor, end_factor, total_iters.
    # null = disabled (action_bonus_coef stays constant). Silently skipped if action_bonus_coef is null.
    action_bonus_coef_scheduler: dict | None = None
    # SR-gated tq_coef ramp (see utils/cfg_schedulers.SRGatedCoefScheduler): once
    # eval/success_rate >= sr_threshold, ramp tq_coef linearly toward target_coef over
    # ramp_evals qualifying evals; if success_rate drops below sr_floor, retreat one step.
    # Keys: target_coef, sr_threshold, sr_floor, ramp_evals (default 10). None = disabled
    # (tq_coef stays at env_cfg_overrides.tq_coef throughout, as before).
    tq_coef_schedule: dict | None = None
    # SR-gated ramp of env_cfg.forward_reward_scale (shaping, action_bonus and goal reward
    # together) from 1.0 toward target_scale. Keys: target_scale, sr_threshold, sr_floor,
    # ramp_evals (default 10). None = disabled (scale stays 1.0).
    forward_reward_scale_schedule: dict | None = None
    # SR-gated ramp of env_cfg.smooth_coef (motion-smoothness penalty) from
    # env_cfg_overrides.smooth_coef toward target_coef, same rules as tq_coef_schedule.
    # Keys: target_coef, sr_threshold, sr_floor, ramp_evals (default 10). None = disabled.
    smooth_coef_schedule: dict | None = None
    # Validation eval on a second terrain, to measure overfitting to the training course while
    # training runs. IsaacLab allows one scene per process, so at every in-training eval the
    # checkpoint just saved is evaluated by a separate eval_sequence.py process alongside
    # training, and its results are logged as val/* (val.csv) once it finishes. Keys: terrain,
    # num_envs (default 256), repeats (1), timeout_s (3600). None = disabled.
    validation_eval: dict | None = None
    # Terrain rotation: generate the next course in the background while training and swap it into the
    # running sim once the spawn sampler reports the current one exhausted (exit 76 + relaunch only as
    # a fallback). Needs
    # env_cfg_overrides.spawn_sampler. Keys: training/terrain_rotation.py. None = one fixed course.
    terrain_rotation: dict | None = None
    # Co-trained speed net (training/velocity_rl.py): the velocity_controller {type: rl} speed agent's
    # learner config -- il_dir, rates, reward weights. None = the speed controller is not trained.
    velocity_rl: dict | None = None
    # Physics tuning (applied to env_cfg.robot / env_cfg.sim before env creation)
    sim_dt: float = 1 / 400
    decimation: int = 5                  # physics steps per policy step; control_freq = 1 / (sim_dt * decimation)
    solver_position_iterations: int = 16
    solver_velocity_iterations: int = 4
    max_depenetration_velocity: float = 0.15
    bounce_threshold_velocity: float = 0.2
    robot_linear_damping: float = 0.05
    robot_angular_damping: float = 0.05
    robot_max_linear_velocity: float = 10.0
    robot_max_angular_velocity: float = 720.0
    physx_gpu_heap_capacity: int = 2**28
    physx_gpu_temp_buffer_capacity: int = 2**26
    physx_gpu_max_num_partitions: int = 8
    physx_gpu_found_lost_aggregate_pairs_capacity: int = 2**27  # 128M; increase if PhysX logs buffer overflow

    log_raw_accel: bool = False
    log_raw_accel_interval: int = 50   # flush every N reward steps; 0 = only at run end


# ============================================================
# BLOCK 4 — FtrSequenceTrainer
# ============================================================

_PR_SET_PDEATHSIG = 1
_libc_prctl = ctypes.CDLL("libc.so.6", use_errno=True).prctl
_VAL_KEYS = ("success_rate", "failure_rate", "explosion_rate", "tq_episode", "tq_success", "tq_scored", "mean_step_reward")


def _die_with_parent() -> None:
    # A trainer that os._exit(75)s must not leave its validation eval holding the GPU
    # through the respawn.
    _libc_prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)


class FtrSequenceTrainer:
    """PPO trainer for a receding-horizon policy: one RL step is T_a control steps.

    Structurally identical to FtrPPOTrainer, with three differences that all follow from
    action chunking:

    1. The env is wrapped in ActionChunkEnv, so ``action`` is a flattened T_p x action_dim
       chunk and ``reward`` is the discounted sum over the executed prefix.
    2. A CatFrames transform (after VecNorm) writes the T_o observation window to
       ``obs_history``, which is what the policy reads. It must be a stored tensordict key,
       not a per-env ring buffer, because PPO trains on shuffled minibatches.
    3. ``total_frames`` keeps counting CONTROL steps while the collector and replay buffer
       count macro-step TRANSITIONS; the two differ by a factor of T_a. Keeping
       ``total_frames`` in control steps is what lets slurm/lib/respawn_common.sh budget a
       respawn correctly and keeps the frame axis comparable with the marv_rl baseline.
    """

    def __init__(self, raw_config: "DictConfig", ftr_gym_env: gymnasium.Env, optuna_trial=None):
        self.optuna_trial = optuna_trial
        self.config = FtrSequenceConfig(**raw_config)
        self.device = set_device(self.config.device)
        self.rng = seed_all(self.config.seed)

        self.run_logger = RunLogger(
            train_config=raw_config,  # RunLogger expects DictConfig
            category="sequence",
            use_wandb=self.config.use_wandb,
            use_tensorboard=self.config.use_tensorboard,
            step_metric_name="collected_frames",
        )
        self._eval_num_env_types = self.config.eval_num_env_types or default_num_env_types(self.config.terrain)
        self._eval_env_type_names = load_env_type_names(self.config.terrain, self.config.eval_env_names_yaml, self._eval_num_env_types)
        self._eval_per_spot_csv = self.run_logger.logpath / "eval_per_spot.csv"
        if self.optuna_trial is not None:
            self.optuna_trial.set_user_attr("logpath", str(self.run_logger.logpath))
        self.term_logger = get_terminal_logger("ftr_ppo_train")

        if self.config.log_raw_accel:
            ftr_gym_env.unwrapped.cfg.log_raw_accel_path = str(self.run_logger.logpath / "raw_accel.npz")
        self.term_logger.info(
            f"Seed: {self.config.seed}  "
            f"(random ✓  numpy ✓  torch ✓  cuda ✓)"
        )

        # ---- environment ----
        # T_a is baked into the wrapper, so from here down one "step" is one macro step.
        # self.ftr_torchrl_env is the CHUNKED env: run_tracked_rollout and the eval path
        # step it, and ActionChunkEnv forwards every accumulator call to the inner env, so
        # all rew/* and state/* numbers keep their per-control-step meaning.
        self.inner_env = FtrTorchRLEnv(
            ftr_gym_env,
            encoder_opts=self.config.ftr_obs_encoder_opts,
            device=self.device,
            shock_scale=self.config.env_cfg_overrides.get("shock_scale"),
        )
        self.T_a = self.config.execution_horizon
        self._exec_std = None
        if self.config.execution_horizon_random:
            self._exec_std = (
                float(self.config.execution_horizon_std) if self.config.execution_horizon_std is not None
                else float(self.config.prediction_horizon - self.T_a)
            )
        self._masked_loss = bool(
            self.config.logprob_prefix_only or self.config.execution_horizon_random or self.config.tail_consistency_coef > 0
        )
        self.ftr_torchrl_env = ActionChunkEnv(
            self.inner_env,
            prediction_horizon=self.config.prediction_horizon,
            execution_horizon=self.T_a,
            control_gamma=self.config.control_gamma,
            execution_horizon_std=self._exec_std,
        )
        # Frames per macro step the budget divides by: T_a, or E[exec_len] under randomisation.
        self.T_a_mean = self.ftr_torchrl_env.expected_execution_horizon
        if self._exec_std is not None:
            self.term_logger.info(
                f"Random execution horizon: std={self._exec_std:.3g}, E[exec_len]={self.T_a_mean:.3f}, "
                f"p={[round(float(v), 3) for v in self.ftr_torchrl_env._exec_probs]}"
            )
        self.env = self.ftr_torchrl_env
        _macro_gamma = self.config.gae_opts.get("gamma")
        _expected = self.config.control_gamma ** self.T_a
        if _macro_gamma is not None and abs(_macro_gamma - _expected) > 1e-9:
            get_terminal_logger("ftr_sequence_train").warning(
                "gae_opts.gamma (%.10f) != control_gamma ** execution_horizon (%.10f). "
                "GAE discounts macro steps, so unless this is deliberate the config should "
                "use gamma: ${pow:${control_gamma},${execution_horizon}}.",
                _macro_gamma, _expected,
            )

        # ---- policy ----
        policy_cfg = self.config.policy_config(**self.config.policy_opts)
        self.actor_value_wrapper, self.optim_groups, policy_transforms = policy_cfg.create(
            env=self.env,
            weights_path=self.config.policy_weights_path,
            device=self.device,
        )
        self.actor_operator = self.actor_value_wrapper.get_policy_operator()
        self.value_operator = self.actor_value_wrapper.get_value_operator()
        if self.config.policy_weights_path is not None:
            self.term_logger.info(f"Loaded policy weights from {self.config.policy_weights_path}")

        # ---- transforms + VecNorm ----
        # CatFrames writes the T_o observation window to "obs_history" AFTER VecNorm, so
        # the stacked frames are already normalised. padding="same" repeats the first frame
        # at episode start, matching the paper and the BC dataset builder.
        obs_history_transform = CatFrames(
            N=self.config.history_len,
            dim=-1,
            in_keys=[OBS_KEY],
            out_keys=["obs_history"],
            padding="same",
        )
        self.env, self.vecnorm = make_transformed_env(
            self.ftr_torchrl_env,
            self.config,
            policy_transforms,
            post_vecnorm_transforms=[obs_history_transform],
        )
        if self.config.vecnorm_weights_path is not None:
            self.vecnorm.load_state_dict(
                torch.load(self.config.vecnorm_weights_path, map_location=self.device), strict=False
            )
            self.term_logger.info(f"Loaded vecnorm weights from {self.config.vecnorm_weights_path}")

        # ---- auto-resume from crash checkpoint ----
        self.crash_checkpoint = None
        self._check_and_load_crash_checkpoint()

        # ---- data collection ----
        # The collector counts macro-step transitions; self.config.total_frames counts
        # control steps. They differ by T_a — see the class docstring.
        iteration_size = self.config.time_steps_per_batch * self.config.num_robots
        # ---- co-trained speed agent (velocity_rl) ----
        # Attached to the env's rl velocity controller before the collector's first step, so the
        # agent drives (and records) from the first transition on.
        self.velocity_agent = None
        if self.config.velocity_rl is not None:
            from marv_rl_training.training.velocity_rl import make_agent
            _ftr = ftr_gym_env.unwrapped
            _ctrl = getattr(_ftr, "_vel_ctrl", None)
            if not hasattr(_ctrl, "attach"):
                raise ValueError("velocity_rl needs env_cfg_overrides.velocity_controller {type: rl, weights: ...}")
            vrl = OmegaConf.to_container(self.config.velocity_rl, resolve=True) \
                if OmegaConf.is_config(self.config.velocity_rl) else dict(self.config.velocity_rl)
            self.velocity_agent = make_agent(vrl, _ftr.num_envs, _ftr.step_dt, self.device)
            _ctrl.attach(self.velocity_agent)
            self.term_logger.info(f"velocity_rl: speed agent from {vrl.get('il_dir')} attached "
                                  f"(records {self.velocity_agent.K} of {_ftr.num_envs} envs)")

        self.collector = SyncDataCollector(
            self.env,
            self.actor_operator,
            frames_per_batch=iteration_size,
            total_frames=int(self.config.total_frames / self.T_a_mean),
            **collector_opts(self.config.data_collector_opts),
            device=self.device,
        )
        # Replay buffer lives on CPU to avoid CUDA memory pressure competing with PhysX
        self.replay_buffer = TensorDictReplayBuffer(
            storage=LazyTensorStorage(max_size=iteration_size, ndim=1, device="cpu"),
            sampler=SamplerWithoutReplacement(drop_last=True, shuffle=True),
            batch_size=self.config.frames_per_sub_batch,
            dim_extend=0,
        )

        # ---- GAE + PPO loss ----
        self.advantage_module = GAE(
            **self.config.gae_opts,
            value_network=self.value_operator,
            time_dim=1,
            device=self.device,
            differentiable=False,
        )
        self.advantage_module = self.advantage_module.to(self.config.training_dtype)
        _critic_for_loss = (
            self.actor_value_wrapper.get_value_head()
            if isinstance(self.actor_value_wrapper, ActorValueOperator)
            else self.value_operator
        )
        if _is_phase2_diffusion_actor(self.actor_operator):
            # Phase 2. ClipPPOLoss cannot score a diffusion actor: it recomputes log-probs
            # via actor.get_dist(td).log_prob(action), and the quantity to score is the
            # stored denoising chain, not the final action. make_dppo_loss also refuses
            # entropy_bonus=True, which is fatal-but-silent here (no tractable entropy).
            from marv_rl_training.phase_2_diffusion.diffusion_dppo import make_dppo_loss

            self.loss_module = make_dppo_loss(
                policy_cfg, self.actor_operator, _critic_for_loss, **self.config.ppo_opts
            )
            self.term_logger.info(f"Phase 2: using {type(self.loss_module).__name__}")
        elif self._masked_loss:
            self.loss_module = PrefixMaskedClipPPOLoss(
                self.actor_operator, _critic_for_loss,
                prediction_horizon=self.config.prediction_horizon,
                action_dim=self.ftr_torchrl_env.action_dim,
                tail_consistency_coef=self.config.tail_consistency_coef,
                **self.config.ppo_opts,
            )
            self.term_logger.info(
                f"Prefix-masked PPO loss (random T_a: {self.config.execution_horizon_random}, "
                f"tail_consistency_coef: {self.config.tail_consistency_coef})"
            )
        else:
            self.loss_module = ClipPPOLoss(self.actor_operator, _critic_for_loss, **self.config.ppo_opts)
        self.loss_module = self.loss_module.to(self.config.training_dtype)

        # ---- optimizer + scheduler ----
        self.optim = self.config.optimizer(self.optim_groups, **(self.config.optimizer_opts or {}))
        self.scheduler = self.config.scheduler(self.optim, **(self.config.scheduler_opts or {}))

        _total_iters = self.config.total_frames // (self.config.time_steps_per_batch * self.config.num_robots * self.T_a)

        # ---- step_penalty scheduler ----
        _sp_init = self.config.env_cfg_overrides.get("step_penalty")
        _sp_sched = self.config.step_penalty_scheduler
        if _sp_sched is not None and _sp_init is not None:
            self.step_penalty_scheduler = _make_cfg_scheduler(
                self.ftr_torchrl_env.ftr_env.unwrapped.cfg,
                "step_penalty",
                _sp_init,
                _sp_sched,
                _total_iters,
            )
        else:
            self.step_penalty_scheduler = None

        # ---- action_bonus_coef scheduler ----
        _abc_init = self.config.env_cfg_overrides.get("action_bonus_coef")
        _abc_sched = self.config.action_bonus_coef_scheduler
        if _abc_sched is not None and _abc_init is not None:
            self.action_bonus_scheduler = _make_cfg_scheduler(
                self.ftr_torchrl_env.ftr_env.unwrapped.cfg,
                "action_bonus_coef",
                _abc_init,
                _abc_sched,
                _total_iters,
            )
        else:
            self.action_bonus_scheduler = None

        # ---- tq_coef SR-gated schedule ----
        _tq_sched = self.config.tq_coef_schedule
        _tq_init = self.config.env_cfg_overrides.get("tq_coef")
        if _tq_sched is not None and _tq_init is not None:
            self.tq_coef_scheduler = SRGatedCoefScheduler(
                self.ftr_torchrl_env.ftr_env.unwrapped.cfg,
                "tq_coef",
                _tq_init,
                target_value=_tq_sched["target_coef"],
                sr_threshold=_tq_sched["sr_threshold"],
                sr_floor=_tq_sched["sr_floor"],
                ramp_evals=_tq_sched.get("ramp_evals", 10),
            )
            self.term_logger.info(
                f"tq_coef SR-gated schedule: {_tq_init} -> {_tq_sched['target_coef']} "
                f"(sr_threshold={_tq_sched['sr_threshold']}, sr_floor={_tq_sched['sr_floor']}, "
                f"ramp_evals={_tq_sched.get('ramp_evals', 10)})"
            )
        else:
            self.tq_coef_scheduler = None

        # ---- forward_reward_scale SR-gated schedule ----
        _fwd_sched = self.config.forward_reward_scale_schedule
        if _fwd_sched is not None:
            self.forward_scale_scheduler = SRGatedCoefScheduler(
                self.ftr_torchrl_env.ftr_env.unwrapped.cfg,
                "forward_reward_scale",
                1.0,
                target_value=_fwd_sched["target_scale"],
                sr_threshold=_fwd_sched["sr_threshold"],
                sr_floor=_fwd_sched["sr_floor"],
                ramp_evals=_fwd_sched.get("ramp_evals", 10),
            )
            self.term_logger.info(f"forward_reward_scale SR-gated schedule: 1.0 -> {_fwd_sched['target_scale']} ({_fwd_sched})")
        else:
            self.forward_scale_scheduler = None

        # ---- smooth_coef SR-gated schedule ----
        _sm_sched = self.config.smooth_coef_schedule
        _sm_init = self.config.env_cfg_overrides.get("smooth_coef")
        if _sm_sched is not None and _sm_init is not None and _sm_sched.get("mode") == "slow_start":
            # TCP-style: slow start / linear growth, backs off on a falling SR trend
            _sm_opts = {k: v for k, v in _sm_sched.items() if k not in ("mode", "target_coef")}
            self.smooth_coef_scheduler = SlowStartCoefScheduler(
                self.ftr_torchrl_env.ftr_env.unwrapped.cfg,
                "smooth_coef",
                _sm_init,
                target_value=_sm_sched["target_coef"],
                **_sm_opts,
            )
            self.term_logger.info(f"smooth_coef slow-start schedule: {_sm_init} -> cap {_sm_sched['target_coef']} ({_sm_sched})")
        elif _sm_sched is not None and _sm_init is not None:
            self.smooth_coef_scheduler = SRGatedCoefScheduler(
                self.ftr_torchrl_env.ftr_env.unwrapped.cfg,
                "smooth_coef",
                _sm_init,
                target_value=_sm_sched["target_coef"],
                sr_threshold=_sm_sched["sr_threshold"],
                sr_floor=_sm_sched["sr_floor"],
                ramp_evals=_sm_sched.get("ramp_evals", 10),
            )
            self.term_logger.info(f"smooth_coef SR-gated schedule: {_sm_init} -> {_sm_sched['target_coef']} ({_sm_sched})")
        else:
            self.smooth_coef_scheduler = None

        self._val_proc: subprocess.Popen | None = None
        self._val_meta: dict = {}
        self._last_eval_log: dict[str, float] = {}
        # Overlap gate: the validation runs beside training only when both fit on the card; the
        # job-level state file keeps the measured validation footprint across respawns.
        self._gpu_gate = GpuGate(self.run_logger.logpath.parent / "gpu_gate.json")
        self._held_val: dict[str, float] = {}  # metrics of a validation run blocking (not overlapped)

        # ---- resume optimizer / schedulers / counters (needs all of the above to exist) ----
        self._restore_training_state()

        # ---- domain-randomization overrides proposed for this run ----------------------------------
        # Applied AFTER the checkpoint's ranges/limits are restored, so a proposer decision recorded
        # on disk wins over what the checkpoint carried, and before the rotation object is built,
        # whose dr_spec is read from the live (post-override) specs.
        self._dr_overrides_path = self.run_logger.run_root / "terrain_rotation" / "dr_overrides.json"
        self._dr_overrides_mtime = None
        self._apply_dr_overrides()

        # ---- terrain rotation (needs the restored frame counter: frames on THIS course start here) ----
        self.terrain_rotation = None
        if self.config.terrain_rotation:
            _rot = self.config.terrain_rotation
            _rot = OmegaConf.to_container(_rot, resolve=True) if OmegaConf.is_config(_rot) else dict(_rot)
            self.terrain_rotation = TerrainRotation(
                _rot, self.run_logger.run_root, self.config.terrain, self.ftr_torchrl_env.ftr_env.unwrapped,
                start_frames=getattr(self, "resume_frames", None) or 0, dr_spec=self._live_dr_spec(),
                log=self.term_logger.info,
            )

        self.term_logger.info("Initialized FtrSequenceTrainer.")

    def _check_and_load_crash_checkpoint(self):
        """Check for crash checkpoints or latest step checkpoint and auto-resume.

        Searches the current attempt's weights dir first, then previous attempt dirs
        in reverse order, so a respawned run automatically picks up the best available
        checkpoint from any earlier attempt in the same SLURM job.
        """
        candidate_dirs = self.run_logger.candidate_weight_dirs()

        policy_to_load = None
        vecnorm_to_load = None
        checkpoint_source = None

        for weights_dir in candidate_dirs:
            # Priority 1: crash checkpoint (saved on unhandled exception)
            policy_crash = weights_dir / "policy_crash.pth"
            vecnorm_crash = weights_dir / "vecnorm_crash.pth"
            if policy_crash.exists() and vecnorm_crash.exists():
                policy_to_load = policy_crash
                vecnorm_to_load = vecnorm_crash
                checkpoint_source = f"crash ({weights_dir.parent.name})"
                break

            # Priority 2: latest periodic step checkpoint
            step_policies = sorted(weights_dir.glob("policy_step_*.pth"),
                                   key=lambda p: int(p.stem.split("_")[-1]))
            step_vecnorms = sorted(weights_dir.glob("vecnorm_step_*.pth"),
                                   key=lambda p: int(p.stem.split("_")[-1]))
            if step_policies and step_vecnorms:
                policy_to_load = step_policies[-1]
                vecnorm_to_load = step_vecnorms[-1]
                checkpoint_source = f"step ({weights_dir.parent.name})"
                break

        if policy_to_load and vecnorm_to_load:
            self.term_logger.warning(
                f"Found {checkpoint_source} checkpoint: {policy_to_load.name} / {vecnorm_to_load.name}"
            )
            try:
                policy_state = torch.load(policy_to_load, map_location=self.device)
                self.actor_value_wrapper.load_state_dict(policy_state, strict=False)
                self.term_logger.info(f"Loaded policy from {checkpoint_source} checkpoint")
            except Exception as e:
                self.term_logger.error(f"Failed to load policy: {e}")

            try:
                vecnorm_state = torch.load(vecnorm_to_load, map_location=self.device)
                self.vecnorm.load_state_dict(vecnorm_state, strict=False)
                self.term_logger.info(f"Loaded vecnorm from {checkpoint_source} checkpoint")
            except Exception as e:
                self.term_logger.error(f"Failed to load vecnorm: {e}")

            self.crash_checkpoint = True
            self.term_logger.warning(
                f"Resuming from {checkpoint_source} checkpoint — training may have inconsistent metrics."
            )
        # The optimizer and the schedulers do not exist yet at this point in __init__, so the rest of
        # the training state is restored later, from _restore_training_state().
        self.resume_iteration = None
        self.resume_frames = None

    def _restore_training_state(self):
        """Restore optimizer + scheduler state and the frame/iteration counters.

        Must run *after* the optimizer, the LR scheduler and the config schedulers have been built:
        `_load_training_checkpoint` writes into all of them. Calling it from
        `_check_and_load_crash_checkpoint` (where the policy weights are loaded) is too early — it
        raised ``object has no attribute 'optim'`` (see train_ftr.py, where this was found), which the broad except in
        `_load_training_checkpoint` turned into a warning, so every respawn silently restarted the LR
        and step-penalty schedules from their initial values and reset the frame counter to 0.
        """
        if not self.crash_checkpoint:
            return
        resume_iteration, resume_frames = self._load_training_checkpoint()
        if resume_iteration is not None:
            self.resume_iteration = resume_iteration
            self.resume_frames = resume_frames

    def _curriculum_log(self) -> dict:
        """Spawn-sampler, domain-randomization and rotation state for the per-iteration log."""
        env = self.ftr_torchrl_env.ftr_env.unwrapped
        out = dict(env.spawn_stats()) if hasattr(env, "spawn_stats") else {}
        dr = getattr(env, "_dr", None)
        if dr is not None:
            out.update(dr.stats())
        if self.terrain_rotation is not None:
            out.update(self.terrain_rotation.stats())
        return out

    def _domain_randomizer(self):
        return getattr(self.ftr_torchrl_env.ftr_env.unwrapped, "_dr", None)

    def _live_dr_spec(self) -> dict | None:
        """env_cfg_overrides.domain_randomization rebuilt from the LIVE randomizer specs.

        The course generator plans against this (feasibility.best_case_robot reads
        flipper_up_deg / friction_scale), so it has to carry the current ADR ranges and outer
        limits — after ADR moves and dr_overrides.json — rather than the config text, which goes
        stale from the second course on.
        """
        dr = self._domain_randomizer()
        if dr is None:
            return None
        spec: dict = {}
        for key, s in dr.specs.items():
            val = ({"nominal": s.nominal, "limits": [s.limit_lo, s.limit_hi], "range": [s.lo, s.hi]}
                   if s.adr else {"range": [s.lo, s.hi]})
            if s.log:
                val["log"] = True
            if key.startswith("friction_scale."):
                spec.setdefault("friction_scale", {})[key.split(".", 1)[1]] = val
            else:
                spec[key] = val
        return spec

    def _apply_dr_overrides(self) -> None:
        """Apply <run_root>/terrain_rotation/dr_overrides.json when it changed since the last read.

        Written by the course generator (the curriculum proposer) and re-read only on an mtime
        change, i.e. once per generated course. The file holds either the list of
        {"key", "limit_lo", "limit_hi", "set_range", "reason"} entries, or the generator's
        {"index", "overrides"} envelope. DomainRandomizer.apply_overrides validates and reports.
        """
        dr = self._domain_randomizer()
        if dr is None:
            return
        try:
            mtime = self._dr_overrides_path.stat().st_mtime_ns
        except FileNotFoundError:
            return
        except OSError as e:
            self.term_logger.warning(f"DR overrides: cannot stat {self._dr_overrides_path}: {e}")
            return
        if mtime == self._dr_overrides_mtime:
            return
        try:
            overrides = json.loads(self._dr_overrides_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            self._dr_overrides_mtime = mtime  # a corrupt file is not retried every iteration
            self.term_logger.warning(f"DR overrides: cannot read {self._dr_overrides_path}: {e}")
            return
        self._dr_overrides_mtime = mtime
        if isinstance(overrides, dict):  # rotation.py writes {"index": k, "overrides": [...]}
            overrides = overrides.get("overrides")
        if not isinstance(overrides, list):
            self.term_logger.warning(f"DR overrides: {self._dr_overrides_path} holds neither a list nor "
                                     "an {index, overrides} envelope — ignored")
            return
        report = dr.apply_overrides(overrides)
        applied = 0
        for row in report:
            if row["applied"]:
                applied += 1
            else:
                self.term_logger.warning(f"DR override rejected: {row['key']}: {row['error']}")
        self.term_logger.info(f"DR overrides: {applied}/{len(report)} applied from {self._dr_overrides_path}")

    def _swap_course(self, total_collected_frames: int) -> bool:
        """Swap the next course into the running sim and restart collection on it (no relaunch).
        False = the swap failed before the stage was touched or the env cannot swap: the caller
        falls back to save + exit 76. A failure after the stage changed is not recoverable here
        (the old collider is gone) — it raises, and the crash path respawns on next_course.txt."""
        env = self.ftr_torchrl_env.ftr_env.unwrapped
        name = self.terrain_rotation.next_course
        if not hasattr(env, "swap_terrain"):
            return False
        try:
            from ftr_envs.assets.terrain.terrain import Terrain
            Terrain(name)  # all course files present and readable
        except Exception as e:  # noqa: BLE001
            self.term_logger.warning(f"Terrain rotation: cannot load {name} in-process ({e}); falling back to exit {ROTATE_EXIT_CODE}.")
            return False
        t = env.swap_terrain(name)
        self.config.terrain = name
        self.collector.reset()  # every robot respawns on the new course; history/step counters restart
        self.terrain_rotation.advance(total_collected_frames)
        self._apply_dr_overrides()  # the generator may have written the next course's decisions
        self.term_logger.info(f"Terrain rotation: swapped to {name} in-process at {total_collected_frames} frames "
                              f"(stage {t['stage_s']:.1f} s, physics {t['physics_s']:.1f} s).")
        return True

    def _rotate_and_exit(self, iteration: int, total_collected_frames: int):
        """Save the full training state and hand over to the next course (exit ROTATE_EXIT_CODE)."""
        import os as _os

        self.run_logger.save_weights(self.actor_value_wrapper.state_dict(), f"policy_step_{total_collected_frames}")
        self.run_logger.save_weights(self.vecnorm.state_dict(), f"vecnorm_step_{total_collected_frames}")
        self._export_velocity_agent(f"velocity_rl_step_{total_collected_frames}")
        self._save_training_checkpoint(iteration, total_collected_frames)
        self.term_logger.info(f"Terrain rotation: checkpoint at {total_collected_frames} frames saved; exiting "
                              f"{ROTATE_EXIT_CODE} to relaunch on {self.terrain_rotation.next_course}.")
        self.run_logger.close()
        sys.stdout.flush()
        sys.stderr.flush()
        _os._exit(ROTATE_EXIT_CODE)

    def _save_training_checkpoint(self, iteration: int, total_collected_frames: int):
        """Save training state (optimizers, schedulers, frame count) for resuming."""
        checkpoint = {
            "iteration": iteration,
            "total_collected_frames": total_collected_frames,
            "optimizer_state_dict": self.optim.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
        }
        if self.step_penalty_scheduler is not None:
            checkpoint["step_penalty_scheduler_state_dict"] = self.step_penalty_scheduler.state_dict()
        if self.action_bonus_scheduler is not None:
            checkpoint["action_bonus_scheduler_state_dict"] = self.action_bonus_scheduler.state_dict()
        if self.tq_coef_scheduler is not None:
            checkpoint["tq_coef_scheduler_state_dict"] = self.tq_coef_scheduler.state_dict()
        if self.forward_scale_scheduler is not None:
            checkpoint["forward_scale_scheduler_state_dict"] = self.forward_scale_scheduler.state_dict()
        if self.smooth_coef_scheduler is not None:
            checkpoint["smooth_coef_scheduler_state_dict"] = self.smooth_coef_scheduler.state_dict()
        if self.velocity_agent is not None:
            checkpoint["velocity_agent_state_dict"] = self.velocity_agent.state_dict()
        _dr = getattr(self.ftr_torchrl_env.ftr_env.unwrapped, "_dr", None)
        if _dr is not None:
            checkpoint["domain_randomization"] = _dr.state_dict()
        self.run_logger.save_weights(checkpoint, "training_state")

    def _export_velocity_agent(self, name: str):
        """weights/<name>.pt: the co-trained speed net as TorchScript (eval_sequence pairs it with the
        flipper checkpoint of the same name; the Gazebo velocity node loads it as well)."""
        if self.velocity_agent is not None:
            self.velocity_agent.export(str(self.run_logger.weights_path / f"{name}.pt"))

    def _load_training_checkpoint(self):
        """Load training state and return (iteration, total_collected_frames) to resume from.

        Searches candidate dirs (current attempt, then previous attempts) for training_state.pth.
        """
        training_state_file = None
        for weights_dir in self.run_logger.candidate_weight_dirs():
            candidate = weights_dir / "training_state.pth"
            if candidate.exists():
                training_state_file = candidate
                break
        if training_state_file is None:
            return None, None
        try:
            checkpoint = torch.load(training_state_file, map_location=self.device)
            # Only restore optimizer state if it's non-empty (may be reconstructed from CSV with empty state)
            if checkpoint.get("optimizer_state_dict"):
                try:
                    self.optim.load_state_dict(checkpoint["optimizer_state_dict"])
                except (KeyError, RuntimeError) as e:
                    self.term_logger.warning(
                        f"Failed to load optimizer state (may be OK if reconstructed from CSV): {e}. "
                        f"Optimizer will restart with fresh momentum buffers."
                    )
            else:
                self.term_logger.warning(
                    "Optimizer state is empty (training_state.pth reconstructed from CSV). "
                    "Optimizer momentum will be reset; training may be noisy for first few iterations."
                )
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            if self.velocity_agent is not None and "velocity_agent_state_dict" in checkpoint:
                self.velocity_agent.load_state_dict(checkpoint["velocity_agent_state_dict"])
                self.term_logger.info(f"velocity_rl: restored the speed agent (update {self.velocity_agent.updates})")
            # ⚠ Honour a learning rate CHANGED in the config, keeping the schedule's progress.
            #
            # optim.load_state_dict() restores param_groups including "lr", and an
            # LRScheduler's state_dict restores "base_lrs" — so without this a resume silently
            # reverts an LR change made in the config. The comparison is against the
            # checkpoint's schedule start (initial_lr), not the decayed current lr: comparing
            # with lr reset the rate to its initial value on EVERY resume, which with the
            # chainable LinearLR discarded the decay at each relaunch (terrain rotation
            # relaunches every period). See trainer_common.reconcile_resumed_lrs.
            _cfg_lr = {gp.get("name"): gp.get("lr") for gp in self.optim_groups if gp.get("lr") is not None}
            reconcile_resumed_lrs(self.optim, self.scheduler, _cfg_lr, log=self.term_logger.info)
            if "step_penalty_scheduler_state_dict" in checkpoint and self.step_penalty_scheduler is not None:
                self.step_penalty_scheduler.load_state_dict(checkpoint["step_penalty_scheduler_state_dict"])
            if "action_bonus_scheduler_state_dict" in checkpoint and self.action_bonus_scheduler is not None:
                self.action_bonus_scheduler.load_state_dict(checkpoint["action_bonus_scheduler_state_dict"])
            if "tq_coef_scheduler_state_dict" in checkpoint and self.tq_coef_scheduler is not None:
                self.tq_coef_scheduler.load_state_dict(checkpoint["tq_coef_scheduler_state_dict"])
            if "forward_scale_scheduler_state_dict" in checkpoint and self.forward_scale_scheduler is not None:
                self.forward_scale_scheduler.load_state_dict(checkpoint["forward_scale_scheduler_state_dict"])
            if "smooth_coef_scheduler_state_dict" in checkpoint and self.smooth_coef_scheduler is not None:
                self.smooth_coef_scheduler.load_state_dict(checkpoint["smooth_coef_scheduler_state_dict"])
            _dr = getattr(self.ftr_torchrl_env.ftr_env.unwrapped, "_dr", None)
            if _dr is not None and "domain_randomization" in checkpoint:
                _dr.load_state_dict(checkpoint["domain_randomization"])
                self.term_logger.info(f"Resume: domain randomization ranges restored ({len(checkpoint['domain_randomization']['ranges'])} parameters)")
            self.term_logger.info(
                f"Loaded training checkpoint: resuming from iteration {checkpoint['iteration']}, "
                f"total_collected_frames={checkpoint['total_collected_frames']}"
            )
            return checkpoint["iteration"], checkpoint["total_collected_frames"]
        except Exception as e:
            self.term_logger.warning(f"Failed to load training checkpoint: {e}")
            return None, None

    # ------------------------------------------------------------------
    def train(self):
        try:
            self._train()
            post_log = self._post_training_evaluation()
            final_val = self._poll_validation_eval(wait=True)
            if final_val:
                self.run_logger.log_data(final_val, int(final_val["val/checkpoint_frames"]))
        except KeyboardInterrupt:
            self.term_logger.info("Training interrupted by user.")
            post_log = None
        except Exception as e:
            self.term_logger.error(f"Training failed: {e}")
            traceback.print_exception(e)
            wandb_dead = is_wandb_transport_error(e)
            if is_unrecoverable_gpu_error(e) and not wandb_dead:
                # CUDA context is dead — saving weights and running atexit/Isaac Sim
                # cleanup handlers will deadlock. Exit immediately so the SLURM slot
                # is freed and the job can be requeued rather than hanging for hours.
                self.term_logger.error(f"{type(e).__name__} detected — calling os._exit(75) to skip cleanup.")
                import os as _os
                _os._exit(75)
            if wandb_dead:
                # GPU is fine, only W&B is gone: save locally without it, then respawn.
                self.run_logger.use_wandb = False
            try:
                self.run_logger.save_weights(self.actor_value_wrapper.state_dict(), "policy_crash")
                self.run_logger.save_weights(self.vecnorm.state_dict(), "vecnorm_crash")
                # Save training state so the next attempt restores the correct LR/optimizer position.
                _crash_iter = getattr(self, "_current_iteration", 0)
                _crash_frames = getattr(self, "_current_total_frames", 0)
                self._save_training_checkpoint(_crash_iter, _crash_frames)
                self.term_logger.info(f"Saved crash checkpoint at iter={_crash_iter}, frames={_crash_frames}.")
                if self.config.use_wandb:
                    self.term_logger.info(
                        f"W&B run {self.run_logger.wandb_run_id} will resume when the job restarts."
                    )
            except Exception:
                pass
            if wandb_dead:
                self.run_logger.close()
                self.term_logger.error("W&B transport failure — crash checkpoint saved locally, calling os._exit(75) to respawn.")
                sys.stdout.flush()
                sys.stderr.flush()
                import os as _os
                _os._exit(75)
            raise
        finally:
            if self.run_logger is not None:
                self.run_logger.close()
        return post_log

    def _train(self):
        # Two different units per iteration, deliberately kept apart:
        #   iteration_size    — macro-step transitions; what PPO optimises over.
        #   frames_per_iter   — control steps; what total_frames and the checkpoint names
        #                       count, so the SLURM respawn helper budgets correctly.
        iteration_size = self.config.time_steps_per_batch * self.config.num_robots
        frames_per_iter = iteration_size * self.T_a
        if iteration_size % self.config.frames_per_sub_batch != 0:
            raise ValueError(
                f"iteration_size ({iteration_size}) must be divisible by frames_per_sub_batch "
                f"({self.config.frames_per_sub_batch})"
            )
        self.term_logger.info(
            f"Iteration size: {iteration_size}, frames_per_sub_batch: {self.config.frames_per_sub_batch}, "
            f"optimisation steps per iter: {iteration_size // self.config.frames_per_sub_batch}"
        )
        if "cuda" in str(self.device):
            torch.cuda.empty_cache()

        # Initialize progress bar and resume position.
        # iter_offset shifts i so that total_collected_frames and periodic-save
        # cadence are correct without wasting GPU cycles re-running old rollouts.
        resume_iteration = getattr(self, "resume_iteration", None)
        resume_frames = getattr(self, "resume_frames", None)
        # The checkpoint holds the COMPLETED iteration k, whose frames are (k + 1) x the iteration size,
        # so the next iteration is k + 1. Offsetting by the saved iteration (k) instead numbered the
        # first iteration after every relaunch k again: it was logged and checkpointed under the
        # previous attempt's frame count, so each relaunch lost one iteration from the frame counter
        # (and every schedule driven by it) and overshot the budget by one (found on the terrain
        # rotation E2E test). Derived from the frames, so crash checkpoints are covered too.
        _resumed = getattr(self, "resume_frames", None)
        iter_offset = int(_resumed // frames_per_iter) if _resumed else 0
        # On a respawn the counter carries on from the checkpoint while the collector only collects
        # what is left, so the bar spans resumed + remaining rather than the config's total_frames.
        _pbar_total = self.config.total_frames + (resume_frames or 0)
        pbar = tqdm(total=_pbar_total, desc="FTR receding-horizon training", unit="frames", leave=False)
        if resume_frames is not None:
            pbar.update(resume_frames)
            self.term_logger.info(f"Resuming training — progress bar starting at {resume_frames} frames (iter_offset={iter_offset})")

        _frames_so_far = resume_frames or 0
        for i, tensordict_data in enumerate(self.collector):
            effective_i = i + iter_offset
            if self._exec_std is not None:
                # Random prefix lengths: count the control steps actually executed.
                _frames_this_iter = int(tensordict_data.get(("next", "exec_len")).sum().item())
            else:
                _frames_this_iter = frames_per_iter
            _frames_so_far += _frames_this_iter
            total_collected_frames = _frames_so_far if self._exec_std is not None else (effective_i + 1) * frames_per_iter
            # Track for crash checkpoint
            self._current_iteration = effective_i
            self._current_total_frames = total_collected_frames
            pbar.update(_frames_this_iter)

            # FTR env does not produce "curr_state"; pop safely.
            tensordict_data.pop("curr_state", None)
            tensordict_data.pop(("next", "curr_state"), None)

            self.actor_operator.train()
            self.value_operator.train()
            self.env.train()

            # Before GAE: remove entire env trajectories that contain any explosion step.
            # An explosion teleports the robot to a "safe" origin; the step immediately
            # before the explosion uses V(safe_state) as the GAE bootstrap, which
            # corrupts advantages for the whole preceding segment.  Filtering at the
            # trajectory level (entire row in [num_envs, time]) removes both the
            # explosion step AND the contaminated pre-explosion bootstrap in one shot.
            n_dirty = 0
            explosion_flags = tensordict_data.get(("next", "explosion"), None)
            if explosion_flags is not None:
                has_explosion = explosion_flags.squeeze(-1).any(dim=1)  # [num_envs]
                n_dirty = int(has_explosion.sum().item())
                if n_dirty > 0:
                    tensordict_data = tensordict_data[~has_explosion]
                    self.term_logger.info(
                        f"Excluded {n_dirty}/{self.config.num_robots} env trajectories with explosions from GAE"
                        f" ({self.config.num_robots - n_dirty} clean)"
                    )

            if tensordict_data.batch_size[0] == 0:
                # Every env exploded this iteration — nothing clean to train on.
                self.term_logger.warning("All env trajectories had explosions — skipping update this iteration.")
                self.scheduler.step()
                log = {
                    **self.ftr_torchrl_env.pop_reward_info(),
                    **self.ftr_torchrl_env.pop_termination_info(),
                    **self.ftr_torchrl_env.pop_state_stats(),
                }
                self.run_logger.log_data(log, total_collected_frames)
                continue

            # GAE computed in chunks to avoid CUDA OOM: the CNN encoder flattens to
            # [N*T, 1, 45, 21] which exhausts memory at full batch (512*128=65536).
            # Chunk across the env axis so each pass is ~frames_per_sub_batch frames.
            # NOTE: TorchRL slice views propagate writes to existing keys but NOT new
            # key insertions, so we cat the GAE-produced keys back into the parent.
            _gae_chunk = max(1, self.config.frames_per_sub_batch // self.config.time_steps_per_batch)
            _n_clean = tensordict_data.batch_size[0]
            _chunks = []
            for _c in range(0, _n_clean, _gae_chunk):
                _chunk = tensordict_data[_c:_c + _gae_chunk]
                if self._exec_std is not None:
                    self._variable_gamma_gae(_chunk)
                else:
                    self.advantage_module(_chunk)
                _chunks.append(_chunk)
            for _key in ("advantage", "value_target", "state_value"):
                if _key in _chunks[0].keys():
                    tensordict_data[_key] = torch.cat([_ch[_key] for _ch in _chunks], dim=0)

            if self.config.tail_consistency_coef > 0:
                self._add_tail_targets(tensordict_data)

            # Sanitize any remaining NaN/Inf (should be rare after trajectory filter).
            nan_count = 0
            nan_keys = []
            for key in tensordict_data.keys(include_nested=True, leaves_only=True):
                t = tensordict_data[key]
                if t.is_floating_point():
                    bad = ~t.isfinite()
                    if bad.any():
                        nan_count += int(bad.sum().item())
                        nan_keys.append(f"{key}({bad.sum().item()})")
                        tensordict_data[key] = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
            if nan_count > 0:
                self.term_logger.warning(
                    f"Sanitized {nan_count} non-finite values in rollout tensordict: {', '.join(nan_keys)}"
                )

            flat = tensordict_data.reshape(-1)
            n_valid = flat.shape[0]

            # Reward variance decomposition & gradient contribution (diagnostic).
            # Must be called BEFORE del flat and BEFORE pop_reward_series clears the accum.
            _reward_series = self.ftr_torchrl_env.peek_reward_series()
            reward_grad_stats = (
                _compute_reward_grad_stats(flat, _reward_series, self.config.time_steps_per_batch, self.T_a)
                if (_reward_series and self._exec_std is None) else {}
            )

            rollout_log_prob = flat["sample_log_prob"].mean().item()
            rollout_adv_mean = flat["advantage"].mean().item()
            rollout_adv_std = flat["advantage"].std().item()
            rollout_mean_reward = flat[("next", "reward")].mean().item()
            rollout_mean_state_value = flat["state_value"].mean().item()
            rollout_value_minus_reward = rollout_mean_state_value - rollout_mean_reward

            # action is the FLATTENED chunk; recover [N, T_p, A] and report statistics over
            # the executed prefix only — the discarded tail never reaches the robot.
            action_dim = self.ftr_torchrl_env.action_dim
            chunk = flat["action"].reshape(-1, self.config.prediction_horizon, action_dim)
            executed = chunk[:, : self.T_a]
            _unwrapped = self.ftr_torchrl_env.ftr_env.unwrapped
            # flipper-only policy (env velocity_controller): the chunk holds the flippers alone and
            # v/w are the env's own, logged from what it applied on the last step
            _fo = 0 if getattr(_unwrapped, "flipper_only", False) else 2
            _vw = _unwrapped.actions[:, :2] if _fo == 0 else executed[..., :2]
            action_log = {
                "action/v_mean":  _vw[..., 0].mean().item(),
                "action/v_std":   _vw[..., 0].std().item(),
                "action/w_mean":  _vw[..., 1].mean().item(),
                "action/w_std":   _vw[..., 1].std().item(),
            }
            _env_cfg = _unwrapped.cfg
            if _env_cfg.flipper_control_mode == "state":
                # Columns 2.. are per-state scores; the env applies their argmax (before cooldown).
                _proposed = executed[..., 2:].argmax(dim=-1)
                for si, (sname, _, _) in enumerate(_env_cfg.flipper_states_deg):
                    action_log[f"action/state_{sname}"] = (_proposed == si).float().mean().item()
            else:
                flipper_num = self.ftr_torchrl_env.ftr_env.unwrapped.flipper_num
                flipper_names = ["fl", "fr", "rl", "rr"] if flipper_num == 4 else ["front", "rear"]
                for fi, fname in enumerate(flipper_names):
                    action_log[f"action/flipper_{fname}_mean"] = executed[..., _fo + fi].mean().item()
                    action_log[f"action/flipper_{fname}_std"]  = executed[..., _fo + fi].std().item()
            # Within-chunk temporal smoothness — the quantity action chunking exists to
            # improve. Measured over the whole predicted chunk, and over the flipper block
            # separately since that is where snapping would show up first under position
            # control (which removes the env's 5 deg/step slew limit).
            if self.config.prediction_horizon > 1:
                _delta = (chunk[:, 1:] - chunk[:, :-1]).abs()
                action_log["action/chunk_step_delta"] = _delta.mean().item()
                action_log["action/chunk_step_delta_flipper"] = _delta[..., _fo:].mean().item()
                action_log["action/chunk_step_delta_max"] = _delta.max().item()
            # ⚠ The three metrics above are computed on SAMPLED actions, so while the policy's
            # scale is still ~1 they measure sampling noise, not the predicted trajectory: for
            # near-independent actions on [-1,1] the expected step delta is 2/3, and the first
            # shakedown duly sat at 0.7239 -> 0.7224 across ten iterations no matter what the
            # network was doing. The mean chunk (loc) is the actual predicted trajectory, and
            # scale_mean says whether the policy is concentrating at all — log both, or a flat
            # chunk_step_delta is uninterpretable.
            if "loc" in flat.keys():
                _loc = flat["loc"].reshape(-1, self.config.prediction_horizon, action_dim)
                if self.config.prediction_horizon > 1:
                    _ld = (_loc[:, 1:] - _loc[:, :-1]).abs()
                    action_log["action/loc_step_delta"] = _ld.mean().item()
                    action_log["action/loc_step_delta_flipper"] = _ld[..., _fo:].mean().item()
                action_log["action/loc_abs_mean"] = _loc.abs().mean().item()
            if "scale" in flat.keys():
                action_log["action/scale_mean"] = flat["scale"].mean().item()
            # Phase 2 health. C-TRAC's lesson: a collapsed latent looked fine on the success
            # curve for 22M frames. The analogous silent failure here is a denoising chain
            # that has stopped doing anything — if the late chain_delta_k are ~0 the chain is
            # inert and K_infer is wasted compute; if the early ones are ~0 the schedule is
            # wrong. Logged from the first iteration, not added after something looks off.
            if "denoise_chain" in flat.keys():
                _ch = flat["denoise_chain"]                      # [N, K+1, A, T_p]
                _cd = (_ch[:, 1:] - _ch[:, :-1]).abs().mean(dim=(0, 2, 3))
                for _i, _v in enumerate(_cd.tolist()):
                    action_log[f"diff/chain_delta_k{_i}"] = _v
                action_log["diff/chain_delta_total"] = _cd.sum().item()
            if "sample_log_prob" in flat.keys():
                action_log["diff/logprob_std"] = flat["sample_log_prob"].std().item()
                action_log["diff/logprob_mean"] = flat["sample_log_prob"].mean().item()
            # TanhNormal conditioning. With scale=1 in PRE-tanh space the sampled actions
            # pile up against +-1, where recovering the pre-tanh value (atanh) explodes and
            # log-prob becomes hypersensitive: ClipPPOLoss re-evaluates the STORED action
            # under the updated policy, so a saturated sample can move the ratio far out of
            # the clip band even when loc and scale have barely changed. That is exactly the
            # contradiction seen on attempt 2 (scale 1.0000, loc 0.02, clip_fraction 0.345).
            # sat_frac is the direct measurement; if it is large, lower the initial scale
            # rather than the learning rate.
            _a = flat["action"]
            action_log["action/sat_frac_099"] = (_a.abs() > 0.99).float().mean().item()
            action_log["action/sat_frac_09"] = (_a.abs() > 0.9).float().mean().item()
            action_log["action/abs_mean"] = _a.abs().mean().item()

            self.replay_buffer.extend(flat)
            del tensordict_data, flat
            if "cuda" in str(self.device):
                torch.cuda.empty_cache()

            n_subbatches = max(1, n_valid // self.config.frames_per_sub_batch)
            skipped_updates = 0
            # Accumulate the loss diagnostics across EVERY sub-batch. Taking them from the
            # loop variable afterwards (what train_ftr.py does) reports only the last
            # sub-batch of the last epoch while calling it "mean_*", which hides how the
            # policy drifted across the 160 updates inside one iteration — exactly the
            # quantity clip_fraction exists to measure.
            _diag_sum: dict[str, float] = {}
            _diag_n = 0
            _epochs_run = 0
            _stopped_on_kl = False
            for _j in range(self.config.epochs_per_batch):
                _epoch_kl, _epoch_kl_n = 0.0, 0
                for _k in range(n_subbatches):
                    sub_batch = self.replay_buffer.sample().to(self.device)
                    loss_vals = self.loss_module(sub_batch)
                    for _dk in ("clip_fraction", "kl_approx", "kl_approx_raw", "kl_step_first", "kl_step_last", "entropy", "loss_objective", "loss_critic", "loss_tail", "tail_mse", "exec_len_mean"):
                        if _dk in loss_vals.keys():
                            _diag_sum[_dk] = _diag_sum.get(_dk, 0.0) + loss_vals[_dk].mean().item()
                    _diag_n += 1
                    if "kl_approx" in loss_vals.keys():
                        _kl_now = float(loss_vals["kl_approx"].mean().item())
                        _epoch_kl += _kl_now
                        _epoch_kl_n += 1
                        # Break INSIDE the epoch too. Checking only between epochs lets a
                        # whole pass of sub-batch updates run before the guard sees
                        # anything, which is where the damage happens: Phase 2 job 11513387
                        # reached kl_approx 2037 in its first iteration, destroying a BC
                        # warm start (chunk_step_delta 0.052 -> 0.63) despite epochs_run
                        # correctly reporting 1. The per-epoch check was measuring a fire
                        # after the building had burned down. Uses a multiple of target_kl
                        # so ordinary sub-batch noise does not trip it.
                        if self.config.target_kl is not None and _kl_now > 4.0 * self.config.target_kl:
                            _stopped_on_kl = True
                            break
                    loss_value = loss_vals["loss_objective"] + loss_vals["loss_critic"]
                    if "loss_entropy" in loss_vals.keys():
                        loss_value = loss_value + loss_vals["loss_entropy"]
                    if "loss_tail" in loss_vals.keys():
                        loss_value = loss_value + loss_vals["loss_tail"]
                    loss_value.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.actor_value_wrapper.parameters(),
                        self.config.max_grad_norm,
                        error_if_nonfinite=False,
                        norm_type=self.config.clip_grad_norm_p,
                    )
                    if not grad_norm.isfinite():
                        self.term_logger.warning(f"Skipping update: non-finite grad norm ({grad_norm:.4g})")
                        self.optim.zero_grad()
                        skipped_updates += 1
                    else:
                        self.optim.step()
                        self.optim.zero_grad()
                _epochs_run += 1
                if _stopped_on_kl:
                    break
                # Also checked per epoch: a single minibatch's kl_approx is
                # noisy enough to trip constantly, and the quantity we care about is the
                # drift accumulated over a pass, not the excursion of one batch.
                if self.config.target_kl is not None and _epoch_kl_n:
                    if (_epoch_kl / _epoch_kl_n) > self.config.target_kl:
                        _stopped_on_kl = True
                        break

            if "cuda" in str(self.device):
                torch.cuda.empty_cache()

            self.scheduler.step()
            if self.step_penalty_scheduler is not None:
                self.step_penalty_scheduler.step()
            _sp_current = self.step_penalty_scheduler.current_value if self.step_penalty_scheduler is not None else self.config.env_cfg_overrides.get("step_penalty")
            if self.action_bonus_scheduler is not None:
                self.action_bonus_scheduler.step()
            _abc_current = self.action_bonus_scheduler.current_value if self.action_bonus_scheduler is not None else self.config.env_cfg_overrides.get("action_bonus_coef")
            _tq_current = self.tq_coef_scheduler.current_value if self.tq_coef_scheduler is not None else self.config.env_cfg_overrides.get("tq_coef")

            log = {
                **action_log,
                **reward_grad_stats,
                **self.ftr_torchrl_env.pop_reward_info(),
                **self.ftr_torchrl_env.pop_termination_info(),
                **self.ftr_torchrl_env.pop_state_stats(),
                **self._curriculum_log(),
                "train/mean_reward": rollout_mean_reward,
                "train/mean_state_value": rollout_mean_state_value,
                "train/value_minus_reward": rollout_value_minus_reward,
                "train/mean_advantage_GAE": rollout_adv_mean,
                "train/mean_action_sample_log_prob": rollout_log_prob,
                "train/mean_critic_loss": _diag_sum.get("loss_critic", 0.0) / max(1, _diag_n),
                "train/mean_objective_loss": _diag_sum.get("loss_objective", 0.0) / max(1, _diag_n),
                "train/mean_entropy_loss": (
                    loss_vals["loss_entropy"].mean().item() if "loss_entropy" in loss_vals.keys() else 0.0
                ),
                "train/mean_entropy": _diag_sum.get("entropy", 0.0) / max(1, _diag_n),
                "train/mean_kl_approx": _diag_sum.get("kl_approx", 0.0) / max(1, _diag_n),
                # Present only under DPPOPerStepClipLoss with step_weighting="snr" (absent
                # keys default to 0.0, same convention as every other _diag_sum.get above).
                # kl_approx_raw is the pre-weighting quantity, comparable across configs
                # regardless of step_weighting; kl_step_first/last are the noisiest vs
                # near-clean denoising step's own KL, unweighted -- this is the direct,
                # per-run check for whether the early steps are actually the ones driving
                # the throttle (the hypothesis step_weighting="snr" is built on), instead of
                # inferring it indirectly from how the aggregate mean_kl_approx moves.
                "train/mean_kl_approx_raw": _diag_sum.get("kl_approx_raw", 0.0) / max(1, _diag_n),
                "train/mean_kl_step_first": _diag_sum.get("kl_step_first", 0.0) / max(1, _diag_n),
                "train/mean_kl_step_last": _diag_sum.get("kl_step_last", 0.0) / max(1, _diag_n),
                "train/mean_clip_fraction": _diag_sum.get("clip_fraction", 0.0) / max(1, _diag_n),
                # Present only under PrefixMaskedClipPPOLoss (random T_a / tail consistency).
                **({"train/mean_exec_len": _diag_sum["exec_len_mean"] / max(1, _diag_n)} if "exec_len_mean" in _diag_sum else {}),
                **({"train/mean_tail_loss": _diag_sum["loss_tail"] / max(1, _diag_n),
                    "train/mean_tail_mse": _diag_sum["tail_mse"] / max(1, _diag_n)} if "loss_tail" in _diag_sum else {}),
                # Last sub-batch only — the END-of-iteration drift, vs the mean above.
                "train/final_clip_fraction": loss_vals["clip_fraction"].mean().item(),
                "train/final_kl_approx": loss_vals["kl_approx"].mean().item(),
                "train/mean_advantage": rollout_adv_mean,
                "train/std_advantage": rollout_adv_std,
                "train/total_grad_norm": grad_norm.item(),
                **{f"train/{g['name']}_lr": g["lr"] for g in self.optim.param_groups},
                "train/step_penalty": _sp_current if _sp_current is not None else 0.0,
                "train/action_bonus_coef": _abc_current if _abc_current is not None else 0.0,
                "train/tq_coef": _tq_current if _tq_current is not None else 0.0,
                "train/smooth_coef": (self.smooth_coef_scheduler.current_value if self.smooth_coef_scheduler is not None
                                      else (self.config.env_cfg_overrides.get("smooth_coef") or 0.0)),
                **(self.smooth_coef_scheduler.diagnostics("train/smooth_sched")
                   if isinstance(self.smooth_coef_scheduler, SlowStartCoefScheduler) else {}),
                "train/forward_reward_scale": self.forward_scale_scheduler.current_value if self.forward_scale_scheduler is not None else 1.0,
                "train/epochs_run": _epochs_run,
                # Sub-batch updates that actually landed. epochs_run alone is not enough
                # once target_kl can break mid-epoch: a run reporting epochs_run=1 might
                # have done 32 updates or 1, and those are completely different training
                # regimes. Without this the only way to tell was to infer it from the KL.
                "train/updates_run": _diag_n,
                "train/updates_possible": self.config.epochs_per_batch * n_subbatches,
                "train/stopped_on_kl": float(_stopped_on_kl),
                "explosions/dirty_envs": n_dirty,
                "explosions/skipped_updates": skipped_updates,
                "explosions/skipped_updates_frac": skipped_updates / (n_subbatches * self.config.epochs_per_batch),
            }

            if self.velocity_agent is not None:
                # its transitions are this batch's, recorded while the collector stepped the env
                log.update(self.velocity_agent.update())
                log.update(self.velocity_agent.pop_stats())

            save_every = self.config.save_weights_every or self.config.eval_and_save_every
            if effective_i % save_every == 0:
                self.run_logger.save_weights(self.actor_value_wrapper.state_dict(), f"policy_step_{total_collected_frames}")
                self.run_logger.save_weights(self.vecnorm.state_dict(), f"vecnorm_step_{total_collected_frames}")
                self._export_velocity_agent(f"velocity_rl_step_{total_collected_frames}")
                self._save_training_checkpoint(effective_i, total_collected_frames)
            if effective_i % self.config.eval_and_save_every == 0 and effective_i > 0:
                try:
                    eval_log = self._get_eval_rollout_results()
                    for _ in range(self.config.eval_repeats - 1):
                        for k, v in self._get_eval_rollout_results().items():
                            eval_log[k] += v
                    if self.config.eval_repeats > 1:
                        for k in eval_log:
                            eval_log[k] /= self.config.eval_repeats
                    log.update(eval_log)

                    if self.tq_coef_scheduler is not None:
                        self.tq_coef_scheduler.on_eval(eval_log.get("eval/success_rate", 0.0))
                    if self.forward_scale_scheduler is not None:
                        self.forward_scale_scheduler.on_eval(eval_log.get("eval/success_rate", 0.0))
                    if self.smooth_coef_scheduler is not None:
                        self.smooth_coef_scheduler.on_eval(eval_log.get("eval/success_rate", 0.0), frames=total_collected_frames)
                    self._last_eval_log = eval_log
                    self._launch_validation_eval(total_collected_frames, eval_log)

                    if self.optuna_trial is not None:
                        eval_step = i // self.config.eval_and_save_every
                        success_rate = eval_log.get("eval/success_rate", 0.0)
                        self.optuna_trial.report(success_rate, eval_step)

                        if self.optuna_trial.should_prune():
                            self.term_logger.info(
                                f"Trial pruned at iteration {i} "
                                f"(eval_step={eval_step}, success_rate={success_rate:.3f})"
                            )
                            raise optuna.TrialPruned()
                except optuna.TrialPruned:
                    raise  # must propagate — don't catch in RuntimeError handler
                except RuntimeError as e:
                    if "CUDA" in str(e):
                        self.term_logger.warning(f"Eval CUDA error — GPU context corrupted. Exiting immediately to avoid cleanup hang.")
                        import os as _os
                        _os._exit(75)
                    self.term_logger.warning(f"Eval rollout failed (physics explosion): {e}. Skipping eval metrics this checkpoint.")

            log.update(self._poll_validation_eval())
            self.run_logger.log_data(log, total_collected_frames)
            # no rotation on the last iteration: nothing would train on the new course
            if self.terrain_rotation is not None and total_collected_frames < _pbar_total:
                # the generator plans against the robot envelope current when it starts
                self._apply_dr_overrides()
                self.terrain_rotation.dr_spec = self._live_dr_spec()
                if self.terrain_rotation.step(total_collected_frames):
                    if not (self.terrain_rotation.in_process and self._swap_course(total_collected_frames)):
                        self._rotate_and_exit(effective_i, total_collected_frames)

        # Name the final checkpoint by the CUMULATIVE frame count, not config.total_frames.
        # They are the same on a fresh run, but on a cross-job resume config.total_frames is
        # only the ADDITIONAL frames requested — so the final checkpoint would be misnamed
        # and could collide with one from the job being resumed, corrupting the frame
        # accounting (attempt_record_progress reads these names) on any further resume.
        _final_frames = getattr(self, "_current_total_frames", None) or self.config.total_frames
        _final_iter = getattr(self, "_current_iteration", 0)
        self.run_logger.save_weights(self.actor_value_wrapper.state_dict(), "policy_final")
        self.run_logger.save_weights(self.vecnorm.state_dict(), "vecnorm_final")
        self.run_logger.save_weights(self.actor_value_wrapper.state_dict(), f"policy_step_{_final_frames}")
        self.run_logger.save_weights(self.vecnorm.state_dict(), f"vecnorm_step_{_final_frames}")
        self._export_velocity_agent("velocity_rl_final")
        self._export_velocity_agent(f"velocity_rl_step_{_final_frames}")
        # Save the matching training state too. Without this the run ends with weights one
        # save-interval ahead of the optimizer/scheduler state that training_state.pth holds,
        # so a resume restores mismatched pairs — measured on the resume test: weights from
        # frame 32768 but schedules from 28672, silently losing two iterations of schedule
        # progress on every resume.
        self._save_training_checkpoint(_final_iter, _final_frames)

        # Validate the final policy too, alongside the post-training eval; train() collects it.
        if self.config.validation_eval is not None:
            pending = self._poll_validation_eval(wait=True)
            if pending:
                self.run_logger.log_data(pending, _final_frames)
            self._launch_validation_eval(_final_frames, self._last_eval_log)

    def _launch_validation_eval(self, frames: int, train_eval: dict[str, float]) -> None:
        cfg = self.config.validation_eval
        if cfg is None:
            return
        if self._val_proc is not None:
            self.term_logger.warning(f"Validation eval of frame {self._val_meta['frames']} still running — skipping frame {frames}.")
            return
        if not (self.run_logger.weights_path / f"policy_step_{frames}.pth").exists():
            self.term_logger.warning(f"No policy_step_{frames}.pth — skipping validation eval.")
            return
        out_dir = self.run_logger.logpath / "validation" / str(frames)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "results.json").unlink(missing_ok=True)
        cmd = [
            sys.executable, str(Path(__file__).with_name("eval_sequence.py")),
            "--rundir", str(self.run_logger.logpath),
            "--policy", f"policy_step_{frames}.pth", "--vecnorm", f"vecnorm_step_{frames}.pth",
            "--map", cfg["terrain"], "--num_envs", str(cfg.get("num_envs", 256)), "--repeats", str(cfg.get("repeats", 1)),
            "--output_dir", str(out_dir), "--eval_id", f"val_{frames}", "--results_json", str(out_dir / "results.json"),
            "--headless",
        ]
        # Optional PhysX buffer knobs for the eval (eval_sequence.py); absent = its defaults.
        for key, flag in (("physx_gpu_heap_gib", "--physx_gpu_heap_gib"),
                          ("physx_gpu_temp_gib", "--physx_gpu_temp_gib"),
                          ("physx_agg_pairs_pow", "--physx_agg_pairs_pow")):
            if cfg.get(key) is not None:
                cmd += [flag, str(cfg[key])]
        # PyTorch's usable capacity, not nvidia-smi's marketing total (see can_overlap)
        _free_b, _total_b = torch.cuda.mem_get_info()
        overlap = self._gpu_gate.can_overlap(os.getpid(), total_mib=_total_b >> 20)
        if overlap:
            self.term_logger.info(
                f"GPU gate: overlap OK (training {self._gpu_gate.train_peak_mib} MiB, validation estimate "
                f"{self._gpu_gate.val_estimate_mib} MiB, card {self._gpu_gate.decisions[-1]['total_mib']} MiB)")
        if not overlap:
            self.term_logger.info(
                f"GPU gate: training {self._gpu_gate.train_peak_mib} MiB + validation estimate "
                f"{self._gpu_gate.val_estimate_mib} MiB + margin does not fit the card "
                f"({self._gpu_gate.decisions[-1]['total_mib']} MiB): validation of frame {frames} runs alone, training waits")
        log_f = open(out_dir / "eval.log", "w")
        self._val_proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, preexec_fn=_die_with_parent)
        self._val_meta = {
            "frames": frames, "out_dir": out_dir, "log_f": log_f, "start": time.monotonic(),
            "train_sr": train_eval.get("eval/success_rate", math.nan), "train_tq": train_eval.get("eval/tq_episode", math.nan),
        }
        self.term_logger.info(f"Validation eval of frame {frames} on '{cfg['terrain']}' started (pid {self._val_proc.pid}) → {out_dir}")
        if not overlap:
            self._held_val = self._poll_validation_eval(wait=True)

    def _poll_validation_eval(self, wait: bool = False) -> dict[str, float]:
        """val/* metrics of the validation eval once it has finished, else {}. Always the same
        key set, since RunLogger truncates a CSV whose columns change."""
        if self._held_val:  # a blocking validation that already finished: hand its metrics over once
            out, self._held_val = self._held_val, {}
            return out
        if self._val_proc is None:
            return {}
        meta = self._val_meta
        remaining = self.config.validation_eval.get("timeout_s", 3600) - (time.monotonic() - meta["start"])
        if self._val_proc.poll() is None:
            if remaining > 0 and not wait:
                self._gpu_gate.observe_val(self._val_proc.pid)
                return {}
            try:
                # wait in short slices so the validation's GPU footprint is sampled while it runs
                deadline = time.monotonic() + max(remaining, 0)
                while self._val_proc.poll() is None:
                    self._gpu_gate.observe_val(self._val_proc.pid)
                    self._gpu_gate.observe_train(os.getpid())  # training keeps growing during the overlap
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(self._val_proc.args, max(remaining, 0))
                    time.sleep(min(30.0, max(deadline - time.monotonic(), 0.0)) or 0.01)
            except subprocess.TimeoutExpired:
                self._val_proc.kill()
                self._val_proc.wait()
                self.term_logger.warning(f"Validation eval of frame {meta['frames']} timed out and was killed.")
        self._gpu_gate.observe_val(self._val_proc.pid)  # last sample before the process exits
        proc, self._val_proc = self._val_proc, None
        meta["log_f"].close()
        res_path = meta["out_dir"] / "results.json"
        # only a validation that produced results may update the gate's footprint estimate:
        # one that OOMed or timed out reports partial samples (see GpuGate.finish_val)
        self._gpu_gate.finish_val(ok=res_path.exists())
        if not res_path.exists():
            self.term_logger.warning(
                f"Validation eval of frame {meta['frames']} produced no results (exit {proc.returncode}) — see {meta['out_dir'] / 'eval.log'}"
            )
            return {}
        res = json.loads(res_path.read_text())
        out = {f"val/{k}": float(res.get(f"eval/{k}", math.nan)) for k in _VAL_KEYS}
        out["val/checkpoint_frames"] = meta["frames"]
        out["val/train_success_rate"] = meta["train_sr"]
        out["val/train_tq_episode"] = meta["train_tq"]
        out["val/success_rate_gap"] = meta["train_sr"] - out["val/success_rate"]
        out["val/tq_episode_gap"] = meta["train_tq"] - out["val/tq_episode"]
        self.term_logger.info(
            f"Validation eval of frame {meta['frames']}: SR {out['val/success_rate']:.3f} (train {meta['train_sr']:.3f}), "
            f"TQ {out['val/tq_episode']:.3f} (train {meta['train_tq']:.3f})"
        )
        return out

    def _get_eval_rollout_results(self) -> dict[str, float]:
        self.env.eval()
        self.actor_operator.eval()
        # max_episode_length is in control steps; the rollout loop counts macro steps.
        # eval/rollout_steps in the logs is therefore also in macro steps.
        max_eval_steps = self.config.max_eval_steps or max(
            1, (self.ftr_torchrl_env.ftr_env.unwrapped.max_episode_length * 2) // self.T_a
        )
        self.ftr_torchrl_env.enable_per_env_tracking()
        _unwrapped = self.ftr_torchrl_env.ftr_env.unwrapped
        if hasattr(_unwrapped, "spawn_sampler_pause"):
            _unwrapped.spawn_sampler_pause(True)  # eval spawns round-robin, outside the curriculum
        # the co-trained speed agent drives evals with its mean speed and records nothing
        with (self.velocity_agent.evaluating() if self.velocity_agent is not None else contextlib.nullcontext()):
            results, episode_records = run_tracked_rollout(
                self.env, self.ftr_torchrl_env, self.ftr_torchrl_env.ftr_env, self.actor_operator, max_eval_steps,
                num_env_types=self._eval_num_env_types,
                env_type_names=self._eval_env_type_names,
                terrain=self.config.terrain,
            )
        self.ftr_torchrl_env.disable_per_env_tracking()
        if hasattr(_unwrapped, "spawn_sampler_pause"):
            _unwrapped.spawn_sampler_pause(False)
        _eval_reward_info = {k: results.pop(k) for k in list(results) if k.startswith("rew/") or k.startswith("shock/")}
        _shock_keys = (
            "shock/accel_magnitude", "shock/shock_normalised",
            "shock/accel_p90", "shock/accel_p95", "shock/accel_p99",
            "shock/shock_p90_normalised", "shock/shock_p95_normalised", "shock/shock_p99_normalised",
        )
        for _shock_key in _shock_keys:
            if _shock_key in _eval_reward_info:
                results[f"eval/{_shock_key.split('/', 1)[1]}"] = _eval_reward_info[_shock_key]

        if episode_records:
            per_env_rows = aggregate_per_env(
                episode_records=episode_records, env_type_names=self._eval_env_type_names,
                eval_id="train", policy=self.run_logger.run_name, terrain=self.config.terrain,
                repeat=1, obs_stats=results,
            )
            for row in per_env_rows:
                results[f"eval_per_env/{row.env_type_name}_success_rate"] = row.success_rate

            per_spot_rows = aggregate_per_spot(
                episode_records=episode_records, env_type_names=self._eval_env_type_names,
                num_depth_cols=10, eval_id="train", policy=self.run_logger.run_name,
                terrain=self.config.terrain, repeat=1,
            )
            save_per_spot_csv(self._eval_per_spot_csv, per_spot_rows)
        # The next collection happens before the loop body switches modes back, and the
        # chunked env only randomises its horizon in training mode.
        self.env.train()
        self.actor_operator.train()
        return results

    @torch.no_grad()
    def _variable_gamma_gae(self, td) -> None:
        """GAE with a per-transition discount control_gamma ** exec_len (random execution horizon).

        Same estimator as torchrl's GAE (bootstrap cut on ``terminated``, propagation cut on
        ``done``), written out because torchrl takes one scalar gamma. Writes advantage,
        value_target and state_value into ``td`` ([N, T] layout, time_dim=1).
        """
        lmbda = float(self.config.gae_opts.get("lmbda", 0.95))
        self.value_operator(td)
        value = td["state_value"].squeeze(-1)                       # [N, T]
        next_td = td.get("next")
        self.value_operator(next_td)
        next_value = next_td["state_value"].squeeze(-1)
        reward = next_td["reward"].squeeze(-1)
        terminated = next_td["terminated"].squeeze(-1).to(value.dtype)
        done = next_td["done"].squeeze(-1).to(value.dtype)
        gamma = self.config.control_gamma ** next_td["exec_len"].squeeze(-1).to(value.dtype)
        delta = reward + gamma * next_value * (1.0 - terminated) - value
        adv = torch.zeros_like(value)
        running = torch.zeros_like(value[:, 0])
        for t in range(value.shape[1] - 1, -1, -1):
            running = delta[:, t] + gamma[:, t] * lmbda * (1.0 - done[:, t]) * running
            adv[:, t] = running
        td["advantage"] = adv.unsqueeze(-1)
        td["value_target"] = (adv + value).unsqueeze(-1)

    @torch.no_grad()
    def _add_tail_targets(self, td) -> None:
        """tail_target / tail_mask for the consistency loss, on the [N, T] rollout.

        For chunk t with executed prefix exec_len[t], chunk step j >= exec_len[t] predicts the
        same control step as step j - exec_len[t] of chunk t+1. The target is chunk t+1's
        ROLLOUT-TIME mean action (from the stored loc/scale), masked out where t is the last
        step of the batch or the episode ended at t.
        """
        T_p, A = self.config.prediction_horizon, self.ftr_torchrl_env.action_dim
        N, T = td.batch_size
        dist = self.actor_operator.get_dist(td[:1, :1])   # only for support/upscale
        mode = per_dim_tanh_normal(dist, td["loc"], td["scale"]).deterministic_sample.reshape(N, T, T_p, A)
        exec_len = td["next", "exec_len"].reshape(N, T)
        done = td["next", "done"].reshape(N, T)
        target = torch.zeros(N, T, T_p, A, device=mode.device, dtype=mode.dtype)
        mask = torch.zeros(N, T, T_p, dtype=torch.bool, device=mode.device)
        steps = torch.arange(T_p, device=mode.device)
        for t in range(T - 1):
            tau = exec_len[:, t]                                   # [N]
            src = (steps[None, :] - tau[:, None]).clamp(min=0)     # step of chunk t+1
            valid = (steps[None, :] >= tau[:, None]) & (~done[:, t])[:, None]
            gathered = torch.gather(mode[:, t + 1], 1, src[..., None].expand(N, T_p, A))
            target[:, t] = torch.where(valid[..., None], gathered, target[:, t])
            mask[:, t] = valid
        td["tail_target"] = target.reshape(N, T, T_p * A)
        td["tail_mask"] = mask.repeat_interleave(A, dim=2)

    def _post_training_evaluation(self) -> dict[str, float]:
        self.term_logger.info(f"Training finished. Running {self.config.eval_repeats_after_training} final eval(s).")
        avg = self._get_eval_rollout_results()
        for _ in range(self.config.eval_repeats_after_training - 1):
            for k, v in self._get_eval_rollout_results().items():
                avg[k] += v
        for k in avg:
            avg[k] /= self.config.eval_repeats_after_training
        print("\nFinal evaluation results:")
        for k, v in avg.items():
            print(f"  {k}: {v:.4f}")
        return avg


# ============================================================
# BLOCK 5 — Entry point
# ============================================================

def _load_raw_config(config_path: str, cli_overrides: list[str]):
    """Load and merge config YAML, returning a raw OmegaConf DictConfig."""
    parsed = OmegaConf.load(config_path)
    if cli_overrides:
        parsed = OmegaConf.merge(parsed, OmegaConf.from_dotlist(cli_overrides))
    return parsed


if __name__ == "__main__":
    # --play mode: load weights from a finished run directory and visualise
    if args.play is not None:
        play_dir = Path(args.play)
        # Load the config that was saved alongside that run
        saved_cfg_path = play_dir / "config.yaml"
        if not saved_cfg_path.exists():
            raise FileNotFoundError(f"No config.yaml found in {play_dir}")
        raw_cfg = _load_raw_config(str(saved_cfg_path), unknown_args)
        # Override weights paths to point at the saved weights
        weights_dir = play_dir / "weights"
        raw_cfg.policy_weights_path = str(weights_dir / "policy_final.pth")
        raw_cfg.vecnorm_weights_path = str(weights_dir / "vecnorm_final.pth")
        # Sensible play defaults: few envs, no logging
        raw_cfg.use_wandb = False
        raw_cfg.use_tensorboard = False
    else:
        # On SLURM respawn, prefer the config saved by the previous attempt so that
        # reward weights, LR schedule, and all other hyperparameters are identical
        # to what the checkpoint was trained with. Fall back to args.config only when
        # no previous attempt exists (i.e. this is the first run of the job).
        prev_cfg_path = RunLogger.latest_attempt_config()
        if prev_cfg_path is not None:
            print(f"[INFO] Respawn detected — loading config from previous attempt: {prev_cfg_path}", flush=True)
            raw_cfg = _load_raw_config(str(prev_cfg_path), unknown_args)
            if not raw_cfg:
                print(f"[WARNING] Previous attempt config at {prev_cfg_path} is empty — falling back to {args.config}", flush=True)
                raw_cfg = _load_raw_config(args.config, unknown_args)
        else:
            raw_cfg = _load_raw_config(args.config, unknown_args)

    # Apply CLI overrides for num_envs / terrain / task before constructing FtrSequenceConfig
    if args.num_envs is not None:
        raw_cfg.num_robots = args.num_envs
    if args.terrain is not None:
        raw_cfg.terrain = args.terrain
    if args.task is not None:
        raw_cfg.task = args.task

    # Verify CUDA is accessible before importing FTR tasks.
    # Importing ftr_envs.tasks triggers wp.init() (via omni.isaac.lab.envs chain),
    # which crashes with an unhelpful RuntimeError if the CUDA context is dead.
    # Use os._exit() — not sys.exit/raise — so Isaac Sim's atexit handlers are bypassed
    # and the apptainer process terminates immediately instead of hanging for minutes.
    import os
    import torch
    if not torch.cuda.is_available():
        print(
            "FATAL: torch.cuda.is_available() returned False after AppLauncher init.\n"
            "Isaac Sim failed to create a CUDA context (check .err for 'CUDA error 46').\n"
            "This is usually a node-level GPU issue — try a different compute node.",
            flush=True,
        )
        os._exit(1)

    require_cuda()
    import_ftr_tasks()

    # FtrSequenceConfig is built here only to read the env fields build_ftr_gym_env needs.
    _cfg = FtrSequenceConfig(**raw_cfg)
    # physx_autotune="full": identical to the previous inline block for every cluster run
    # (1024 envs > 512 -> gpu_found_lost_aggregate_pairs_capacity 2**27, which the config
    # already sets), and shrinks the GPU buffers at <= 64 envs so train_sequence_debug.sh
    # can run on a laptop GPU -- the A100-sized defaults made simulation-view creation fail
    # there ("Failed to create simulation view backend"). log_raw_accel_path stays None
    # until the trainer patches it below, once RunLogger has decided the run directory.
    ftr_gym_env = build_ftr_gym_env(_cfg, physx_autotune="full")

    if args.play is not None:
        # Visualisation-only: build env + policy, run forever in deterministic mode
        from marv_rl_training.training.common import make_transformed_env
        from torchrl.envs.utils import ExplorationType, set_exploration_type

        env = ActionChunkEnv(
            FtrTorchRLEnv(
                ftr_gym_env,
                encoder_opts=_cfg.ftr_obs_encoder_opts,
                device=_cfg.device,
                shock_scale=_cfg.env_cfg_overrides.get("shock_scale"),
            ),
            prediction_horizon=_cfg.prediction_horizon,
            execution_horizon=_cfg.execution_horizon,
            control_gamma=_cfg.control_gamma,
        )
        policy_cfg = _cfg.policy_config(**_cfg.policy_opts)
        actor_value_wrapper, _, policy_transforms = policy_cfg.create(
            env=env, weights_path=_cfg.policy_weights_path, device=_cfg.device
        )
        env, vecnorm = make_transformed_env(
            env,
            _cfg,
            policy_transforms,
            post_vecnorm_transforms=[
                CatFrames(N=_cfg.history_len, dim=-1, in_keys=[OBS_KEY], out_keys=["obs_history"], padding="same")
            ],
        )
        if _cfg.vecnorm_weights_path:
            vecnorm.load_state_dict(
                torch.load(_cfg.vecnorm_weights_path, map_location=_cfg.device), strict=False
            )
        actor = actor_value_wrapper.get_policy_operator().eval()
        print("Running policy — close the Isaac Sim window to stop.")
        with set_exploration_type(ExplorationType.DETERMINISTIC), torch.inference_mode():
            td = env.reset()
            while simulation_app.is_running():
                td = actor(td)
                td = env.step(td)
                td = td["next"]
    else:
        trainer = FtrSequenceTrainer(raw_cfg, ftr_gym_env)
        try:
            trainer.train()
        except BaseException as _exc:  # noqa: BLE001 — deliberately catching everything, see below
            # ⚠ An exception must NOT be allowed to propagate out of here.
            #
            # The same reason simulation_app.close() is skipped below applies to ordinary
            # interpreter shutdown: Isaac Sim's atexit handlers deadlock. FtrSequenceTrainer
            # .train() force-exits with os._exit(75) on CUDA/W&B errors, but any OTHER
            # exception is re-raised, and an uncaught exception here means Python runs a
            # normal shutdown -> Isaac's atexit -> hang. The job then holds its node until
            # walltime instead of failing, which on amdgpulong is up to 24 h of a GPU per
            # crash. Observed for real: job 11493997 crashed on a tensor-shape bug at
            # 00:10:20, wrote its crash checkpoint, closed the RunLogger — and was still
            # RUNNING 15 minutes later, doing nothing, until it was cancelled by hand.
            #
            # Exit 1, not 75: 75 means "transient, respawn me", and a crash that reaches
            # here is a bug that will recur. The sbatch loop treats non-75 as terminal.
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            import os as _os
            _os._exit(_exc.code if isinstance(_exc, SystemExit) and isinstance(_exc.code, int) else 1)

    # Skip simulation_app.close() — Isaac Sim's shutdown re-initialises GPU foundation
    # and frequently deadlocks, keeping the SLURM slot busy for hours.
    import os as _os
    _os._exit(0)
