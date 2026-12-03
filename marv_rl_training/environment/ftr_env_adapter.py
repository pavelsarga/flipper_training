"""TorchRL EnvBase adapter wrapping an FTR-Benchmark DirectRLEnv gymnasium environment.

Usage:
    # Instantiate AFTER AppLauncher has started Isaac Sim
    ftr_gym_env = gymnasium.make("FTR-Crossing-Direct-v0", ...)
    env = FtrTorchRLEnv(ftr_gym_env, encoder_opts={...}, device="cuda:0")
    check_env_specs(env)
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.data import Binary, Bounded, Composite, Unbounded
from torchrl.envs import EnvBase

if TYPE_CHECKING:
    from gymnasium import Env as GymEnv

# Key under which the flat observation is stored in TensorDicts.
# Must match MarvRLFlatObservation.__class__.__name__ so the encoder TensorDictModule finds it.
# NOTE: checkpoints saved before the FtrFlatObservation -> MarvRLFlatObservation rename used
# "FtrFlatObservation" here; mlp_policy.py's weight loader remaps that key automatically.
OBS_KEY = "MarvRLFlatObservation"


class FtrTorchRLEnv(EnvBase):
    """Wraps an FTR-Benchmark DirectRLEnv (gymnasium API) as a TorchRL EnvBase.

    FTR's DirectRLEnv auto-resets done environments internally at every step and returns
    the post-reset observation for those environments.  TorchRL's SyncDataCollector will
    call _reset() for done envs after each step; at that point FTR has already reset them,
    so _reset() returns the stored last observation without re-triggering a reset.
    """

    _batch_locked = True

    def __init__(
        self,
        ftr_env: GymEnv,
        encoder_opts: dict,
        device: str | torch.device = "cuda:0",
        shock_scale: float | None = None,
    ):
        num_envs: int = ftr_env.unwrapped.num_envs
        super().__init__(device=device, batch_size=[num_envs])

        self.ftr_env = ftr_env
        self._shock_scale: float | None = shock_scale
        self._last_obs: torch.Tensor | None = None
        self._reward_info_accum: dict[str, list[float]] = {}
        self._state_stats_accum: dict[str, list[float]] = {}
        self._term_success: int = 0
        self._term_failure: int = 0
        self._term_explosion: int = 0
        self._term_total: int = 0
        # Traversal quality of finished episodes (extras["tq_episode"], NaN while running):
        # sum/count over all finished episodes, and over the successful ones only.
        self._tq_sum: float = 0.0
        self._tq_n: int = 0
        self._tq_success_sum: float = 0.0
        self._tq_success_n: int = 0
        # NESM flip margin (cm) of finished episodes (extras["nesm_margin_episode"] / "..._min_episode",
        # only set by the nesm_margin module): sum/count of the episode mean, and the worst step.
        self._nesm_sum: float = 0.0
        self._nesm_min_sum: float = 0.0
        self._nesm_n: int = 0

        # Per-robot tracking (disabled by default; activate via enable_per_env_tracking())
        self._per_env_tracking: bool = False
        self._per_env_episodes: torch.Tensor | None = None
        self._per_env_success: torch.Tensor | None = None
        self._per_env_failure: torch.Tensor | None = None
        self._per_env_explosion: torch.Tensor | None = None
        self._per_env_tq_sum: torch.Tensor | None = None
        self._per_env_tq_n: torch.Tensor | None = None

        from marv_rl_training.environment.crash_recorder import from_env as _crash_recorder_from_env
        from marv_rl_training.environment.crash_recorder import install_physx_keepalive, install_physx_sync

        self._crash_recorder = _crash_recorder_from_env(ftr_env)
        install_physx_sync(ftr_env)
        install_physx_keepalive()

        # Instantiate the observation descriptor so make_transformed_env can build VecNorm keys
        # and mlp_policy.py can build the matching encoder. Which descriptor class matches the
        # actual per-step obs vector depends on which RLModule the underlying env is configured
        # with (ftr_env.cfg.module_name) — see rl_modules/registry.py.
        module_name = getattr(ftr_env.unwrapped.cfg, "module_name", "marv_rl")
        if module_name == "atd3qn":
            from rl_modules.atd3qn.atd3qn_observation import ATD3QNObservation

            self.observations = [ATD3QNObservation(env=self, encoder_opts=encoder_opts)]
        elif module_name == "icmd3qn":
            from rl_modules.icmd3qn.icmd3qn_observation import ICMD3QNObservation

            self.observations = [ICMD3QNObservation(env=self, encoder_opts=encoder_opts)]
        elif module_name in ("hfc", "hfcil"):
            from rl_modules.hfc.hfc_observation import HFCObservation

            self.observations = [HFCObservation(env=self, encoder_opts=encoder_opts)]
        elif module_name == "mitriakov":
            from rl_modules.mitriakov.mitriakov_observation import MitriakovObservation

            self.observations = [MitriakovObservation(env=self, encoder_opts=encoder_opts)]
        elif module_name == "creps":
            from rl_modules.creps.creps_observation import CREPSObservation

            self.observations = [CREPSObservation(env=self, encoder_opts=encoder_opts)]
        elif module_name == "ctrac":
            from rl_modules.ctrac.ctrac_observation import CTRACObservation

            self.observations = [CTRACObservation(env=self, encoder_opts=encoder_opts)]
        else:
            from rl_modules.marv_rl.marv_rl_flat_observation import MarvRLFlatObservation

            self.observations = [MarvRLFlatObservation(env=self, encoder_opts=encoder_opts)]

        # ------------------------------------------------------------------ specs
        num_actions: int = ftr_env.unwrapped.cfg.num_actions
        obs_dim: int = self.observations[0].dim
        self.action_spec = Bounded(
            low=-1.0,
            high=1.0,
            shape=(num_envs, num_actions),
            device=device,
            dtype=torch.float32,
        )
        self.observation_spec = Composite(
            {OBS_KEY: Unbounded(shape=(num_envs, obs_dim), device=device, dtype=torch.float32)},
            shape=(num_envs,),
        )
        self.reward_spec = Unbounded(shape=(num_envs, 1), device=device, dtype=torch.float32)
        self.done_spec = Composite(
            {
                "done": Binary(shape=(num_envs, 1), device=device, dtype=torch.bool),
                "terminated": Binary(shape=(num_envs, 1), device=device, dtype=torch.bool),
                "truncated": Binary(shape=(num_envs, 1), device=device, dtype=torch.bool),
                "explosion": Binary(shape=(num_envs, 1), device=device, dtype=torch.bool),
            },
            shape=(num_envs,),
        )

    # ------------------------------------------------------------------
    # EnvBase interface
    # ------------------------------------------------------------------

    def _reset(self, tensordict: TensorDict | None = None) -> TensorDict:
        """Reset some or all environments.

        FTR auto-resets done envs during step(), so for partial resets TorchRL triggers
        after a done signal we return the already-stored post-reset observation.  A full
        reset (None tensordict, e.g. at training start) calls ftr_env.reset() properly.
        """
        if tensordict is not None and "_reset" in tensordict.keys():
            # Partial reset — FTR already handled this in the last step().
            if self._last_obs is not None:
                return TensorDict(
                    {OBS_KEY: self._last_obs.to(self.device)},
                    batch_size=self.batch_size,
                    device=self.device,
                )

        # Full reset (initial collection or explicit full reset).
        obs_dict, _ = self.ftr_env.reset()
        obs = torch.nan_to_num(obs_dict["policy"].to(self.device), nan=0.0, posinf=0.0, neginf=0.0)
        self._last_obs = obs
        return TensorDict({OBS_KEY: obs}, batch_size=self.batch_size, device=self.device)

    def _step(self, tensordict: TensorDict) -> TensorDict:
        action = tensordict["action"].detach().contiguous().to(self.ftr_env.unwrapped.device)
        # Sanitize: NaN/Inf actions would be written as joint targets into PhysX, causing GPU
        # memory corruption (CUDA error 700).  This can happen when a robot's quaternion goes
        # invalid (escaped terrain bounds), propagating NaN through observations → policy → action.
        action = torch.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0)

        if self._crash_recorder is None:
            obs_dict, reward, terminated, truncated, _info = self.ftr_env.step(action)
        else:
            self._crash_recorder.record(action)
            try:
                obs_dict, reward, terminated, truncated, _info = self.ftr_env.step(action)
            except RuntimeError as e:
                self._crash_recorder.dump(e)
                raise
            self._crash_recorder.mark_done(terminated, truncated)

        if isinstance(_info, dict):
            if "reward_components" in _info:
                for k, v in _info["reward_components"].items():
                    self._reward_info_accum.setdefault(k, []).append(v)
            if "state_stats" in _info:
                for k, v in _info["state_stats"].items():
                    self._state_stats_accum.setdefault(k, []).append(v)
            if "success" in _info and "failure" in _info:
                episodes_done = (terminated | truncated).long().sum().item()
                self._term_total += episodes_done
                self._term_success += _info["success"].long().sum().item()
                self._term_failure += _info["failure"].long().sum().item()
                if "explosion" in _info:
                    self._term_explosion += _info["explosion"].long().sum().item()

                nesm_ep = _info.get("nesm_margin_episode", None)
                if nesm_ep is not None:
                    nesm_ep = nesm_ep.to(self.device)
                    has_nesm = ~torch.isnan(nesm_ep)
                    if has_nesm.any():
                        self._nesm_sum += nesm_ep[has_nesm].sum().item()
                        self._nesm_min_sum += _info["nesm_margin_min_episode"].to(self.device)[has_nesm].sum().item()
                        self._nesm_n += int(has_nesm.sum().item())

                tq_ep = _info.get("tq_episode", None)
                if tq_ep is not None:
                    tq_ep = tq_ep.to(self.device)
                    has_tq = ~torch.isnan(tq_ep)
                    if has_tq.any():
                        self._tq_sum += tq_ep[has_tq].sum().item()
                        self._tq_n += int(has_tq.sum().item())
                        succ_tq = has_tq & _info["success"].to(self.device)
                        if succ_tq.any():
                            self._tq_success_sum += tq_ep[succ_tq].sum().item()
                            self._tq_success_n += int(succ_tq.sum().item())

                if self._per_env_tracking:
                    done_mask = (terminated | truncated).squeeze(-1)
                    self._per_env_episodes  += done_mask.long().to(self.device)
                    self._per_env_success   += _info["success"].long().to(self.device)
                    self._per_env_failure   += _info["failure"].long().to(self.device)
                    if "explosion" in _info:
                        self._per_env_explosion += _info["explosion"].long().to(self.device)
                    if "fail_reason" in _info:
                        fr = _info["fail_reason"].to(self.device)
                        self._per_env_fail_reason = torch.where(fr > 0, fr, self._per_env_fail_reason)
                    if tq_ep is not None:
                        self._per_env_tq_sum += torch.nan_to_num(tq_ep, nan=0.0)
                        self._per_env_tq_n   += has_tq.long()

        # Sanitize observation: NaN from invalid robot state (fallen off terrain) must not reach
        # the policy or VecNorm running statistics on the next step.
        obs = torch.nan_to_num(obs_dict["policy"].to(self.device), nan=0.0, posinf=0.0, neginf=0.0)
        self._last_obs = obs  # store for subsequent _reset() calls

        reward = torch.nan_to_num(reward.to(self.device).to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(-1)
        terminated = terminated.to(self.device).unsqueeze(-1)
        truncated = truncated.to(self.device).unsqueeze(-1)
        done = terminated | truncated
        explosion = _info.get("explosion", None) if isinstance(_info, dict) else None
        if explosion is not None:
            explosion = explosion.to(self.device).unsqueeze(-1)
        else:
            explosion = torch.zeros_like(done)

        return TensorDict(
            {
                OBS_KEY: obs,
                "reward": reward,
                "done": done,
                "terminated": terminated,
                "truncated": truncated,
                "explosion": explosion,
            },
            batch_size=self.batch_size,
            device=self.device,
        )

    def peek_reward_series(self) -> dict[str, list[float]]:
        """Return per-step scalar series for all accumulated reward components without clearing.

        Each entry is a list of T floats — one mean-over-envs value per environment step
        collected since the last pop_reward_info() call.  Useful for computing variance
        decomposition and gradient contribution statistics before clearing the accumulator.
        """
        return {k: list(v) for k, v in self._reward_info_accum.items()}

    def pop_reward_info(self) -> dict[str, float]:
        """Return per-component reward means accumulated since the last call, then clear.

        For shock/accel_magnitude also emits p90/p95/p99 percentile keys so callers
        can compute a peak-sensitive normalised metric without losing the mean.
        """
        if not self._reward_info_accum:
            return {}
        result = {k: sum(v) / len(v) for k, v in self._reward_info_accum.items()}
        if "shock/accel_magnitude" in self._reward_info_accum:
            vals = np.asarray(self._reward_info_accum["shock/accel_magnitude"], dtype=np.float32)
            if len(vals) >= 10:
                for pct in (90, 95, 99):
                    p_val = float(np.percentile(vals, pct))
                    result[f"shock/accel_p{pct}"] = p_val
                    if self._shock_scale is not None:
                        result[f"shock/shock_p{pct}_normalised"] = (
                            2.0 / (1.0 + math.exp(-p_val / self._shock_scale)) - 1.0
                        )
        self._reward_info_accum.clear()
        return result

    def pop_state_stats(self) -> dict[str, float]:
        """Return mean of state stats accumulated since the last call, then clear."""
        if not self._state_stats_accum:
            return {}
        result = {k: sum(v) / len(v) for k, v in self._state_stats_accum.items()}
        self._state_stats_accum.clear()
        return result

    def pop_termination_info(self) -> dict[str, float]:
        """Return success/failure rates accumulated since the last call, then clear."""
        if self._term_total == 0:
            return {}
        result = {
            "env/success_rate": self._term_success / self._term_total,
            "env/failure_rate": self._term_failure / self._term_total,
            "explosions/rate": self._term_explosion / self._term_total,
        }
        if self._tq_n > 0:
            # tq_episode: mean over every finished episode; tq_success: over the successful
            # ones; tq_scored: the paper's convention, an obstacle not traversed scores 0.
            result["env/tq_episode"] = self._tq_sum / self._tq_n
            result["env/tq_success"] = (self._tq_success_sum / self._tq_success_n) if self._tq_success_n else 0.0
            result["env/tq_scored"] = self._tq_success_sum / self._tq_n
        if self._nesm_n > 0:
            # mean over finished episodes of the episode-mean margin, and of the episode's worst step
            result["env/nesm_margin_episode"] = self._nesm_sum / self._nesm_n
            result["env/nesm_margin_min_episode"] = self._nesm_min_sum / self._nesm_n
        self._nesm_sum = self._nesm_min_sum = 0.0
        self._nesm_n = 0
        self._term_success = self._term_failure = self._term_explosion = self._term_total = 0
        self._tq_sum = self._tq_success_sum = 0.0
        self._tq_n = self._tq_success_n = 0
        return result

    def enable_per_env_tracking(self) -> None:
        """Activate per-robot episode counters. Call once before the rollout loop."""
        n = self.batch_size[0]
        self._per_env_tracking = True
        self._per_env_episodes  = torch.zeros(n, dtype=torch.long, device=self.device)
        self._per_env_success   = torch.zeros(n, dtype=torch.long, device=self.device)
        self._per_env_failure   = torch.zeros(n, dtype=torch.long, device=self.device)
        self._per_env_explosion = torch.zeros(n, dtype=torch.long, device=self.device)
        self._per_env_tq_sum    = torch.zeros(n, dtype=torch.float32, device=self.device)
        self._per_env_tq_n      = torch.zeros(n, dtype=torch.long, device=self.device)
        self._per_env_fail_reason = torch.zeros(n, dtype=torch.long, device=self.device)   # last one

    def pop_per_env_termination(self) -> dict[int, dict[str, int | float]]:
        """Return per-robot episode counts then reset all counters.

        Returns ``{robot_idx: {"episodes": N, "successes": N, "failures": N, "explosions": N,
        "tq": mean traversal quality of the robot's finished episodes (NaN if none),
        "fail_reason": the env's FAIL_REASONS code of its last failure (0 = none)}}``.
        Only meaningful after ``enable_per_env_tracking()`` was called.
        """
        if not self._per_env_tracking or self._per_env_episodes is None:
            return {}
        tq_n = self._per_env_tq_n.cpu()
        tq_mean = (self._per_env_tq_sum.cpu() / tq_n.clamp(min=1)).tolist()
        result = {
            i: {
                "episodes":   int(self._per_env_episodes[i].item()),
                "successes":  int(self._per_env_success[i].item()),
                "failures":   int(self._per_env_failure[i].item()),
                "explosions": int(self._per_env_explosion[i].item()),
                "tq":         tq_mean[i] if int(tq_n[i]) > 0 else float("nan"),
                "fail_reason": int(self._per_env_fail_reason[i].item()),
            }
            for i in range(self.batch_size[0])
        }
        self._per_env_episodes.zero_()
        self._per_env_success.zero_()
        self._per_env_failure.zero_()
        self._per_env_fail_reason.zero_()
        self._per_env_explosion.zero_()
        self._per_env_tq_sum.zero_()
        self._per_env_tq_n.zero_()
        return result

    def disable_per_env_tracking(self) -> None:
        """Deactivate per-robot episode counters so regular training steps skip the bookkeeping."""
        self._per_env_tracking = False

    def _set_seed(self, seed: int | None) -> None:
        pass  # FTR environments do not support external seeding via this API
