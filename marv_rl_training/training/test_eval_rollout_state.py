"""run_tracked_rollout runs mid-training on the env that keeps training: it must not leave the
env's state as inference tensors (a terrain-rotation swap right after an eval resets the robots
with in-place writes before any training step rebuilds that state)."""
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from marv_rl_training.environment.ftr_env_adapter import OBS_KEY
from marv_rl_training.training.eval_data import run_tracked_rollout

N, OBS = 4, 3


class _Sim:
    """Rebinds its state every step, like Isaac Lab's lazily recomputed data buffers."""

    def __init__(self):
        self.root_state = torch.zeros(N, 13)
        self.positions = torch.zeros(N, 3)
        self.target_positions = torch.ones(N, 3)
        self.start_positions = torch.zeros(N, 3)

    def step(self):
        self.root_state = torch.cat([self.root_state[:, :7] + 0.1, self.root_state[:, 7:]], dim=-1)


class _Env:
    def __init__(self, sim):
        self.sim = sim

    def _td(self):
        return TensorDict({OBS_KEY: torch.zeros(N, OBS)}, batch_size=[N])

    def reset(self):
        self.sim.step()
        return self._td()

    def step(self, td):
        self.sim.step()
        nxt = self._td()
        nxt["reward"] = torch.zeros(N, 1)
        for k in ("done", "terminated", "truncated"):
            nxt[k] = torch.zeros(N, 1, dtype=torch.bool)
        td["next"] = nxt
        return td


def test_eval_leaves_env_state_writable():
    sim = _Sim()
    torchrl_env = SimpleNamespace(device=torch.device("cpu"), batch_size=torch.Size([N]),
                                  observations=[SimpleNamespace(dim=OBS)],
                                  pop_termination_info=dict, pop_reward_info=dict)
    actor = lambda td: td.set("action", torch.zeros(N, 1))  # noqa: E731
    results, _ = run_tracked_rollout(_Env(sim), torchrl_env, SimpleNamespace(unwrapped=sim), actor,
                                     max_steps=3, num_env_types=1, env_type_names=["t"])
    assert results["eval/rollout_steps"] == 3.0
    assert not sim.root_state.is_inference()
    sim.root_state[torch.tensor([0, 2]), :7] = 0.0  # the reset a course swap does next
