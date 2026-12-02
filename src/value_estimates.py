"""Value estimates against true returns during training (Amendment 6).

At regular points in training, this callback asks whether CrossQ's critic estimates the return of
its own policy correctly at the current fatigue level, as in Fig. 7 of Lab 8 and the value-estimate
figures of TD3 (Fujimoto et al., 2018) and REDQ (Chen et al., 2021). At each check:

1. A separate evaluation environment is reset N times (VALUE_EPISODES, default 10). It takes its
   fatigue level from the training clock at reset, exactly like the evaluation episodes.
2. At the first state s0 of each episode the policy samples an action a0, and the critic gives its
   estimate Q(s0, a0), the mean over the critics, with Batch Renormalization in evaluation mode
   (running statistics), as the authors' own bias check does.
3. The policy is then rolled out with sampled actions, as during training, and the true soft
   discounted return from s0 is computed:
       G_soft = r_0 + sum_{t>=1} gamma^t (r_t - alpha * log pi(a_t | s_t)),
   the quantity the SAC/CrossQ critic is trained to estimate. The plain discounted return
   (no entropy term) is stored too.

Hand Reach episodes are cut at 100 steps, and the critic bootstraps through that time limit, so it
estimates the return of an episode that continues. The rollout therefore runs past the 100-step
limit, to VALUE_HORIZON steps (default 500, where gamma^500 = 0.007), or until MyoSuite ends the
episode because the fingertips moved too far away (a true terminal state, which the critic also
treats as terminal).

The random keys of the policy are saved before a check and restored after it, so the check does not
change the training run's randomness, and the evaluation environment is created after the training
environment, so it does not take the training clock (src/fatigue_drift.py).

Output: value_estimates.npz in the run folder, updated after every check:
    timesteps (K,), fatigue_level (K,), q_estimate (K, N), soft_return (K, N), return_ (K, N),
    episode_length (K, N), alpha (K,)

Settings (environment variables): VALUE_EVAL=1 turns it on, VALUE_EVERY (default 10000 steps),
VALUE_EPISODES (default 10), VALUE_HORIZON (default 500).
"""
import os

import gymnasium as gym
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

import fatigue_drift

GAMMA = 0.99


def _base_id(env_id):
    return env_id.replace("Drift-v0", "-v0")


def make_long_env(env_id, horizon, seed):
    """The training task with the same fatigue wrapper but a longer time limit (horizon steps)."""
    return fatigue_drift.FatigueDrift(gym.make(_base_id(env_id), max_episode_steps=horizon, seed=seed))


class ValueEstimateCallback(BaseCallback):
    def __init__(self, env_id, seed, every=None, episodes=None, horizon=None, out_path="value_estimates.npz"):
        super().__init__(verbose=0)
        self.env_id, self.seed = env_id, int(seed)
        self.every = int(every or os.environ.get("VALUE_EVERY", "10000"))
        self.episodes = int(episodes or os.environ.get("VALUE_EPISODES", "10"))
        self.horizon = int(horizon or os.environ.get("VALUE_HORIZON", "500"))
        self.out_path = out_path
        self.env = None
        self.rows = {k: [] for k in ("timesteps", "fatigue_level", "q_estimate", "soft_return", "return_",
                                     "episode_length", "alpha")}

    def _init_callback(self):
        self.env = make_long_env(self.env_id, self.horizon, seed=self.seed + 7777)

    def _sample(self, obs):
        a, logp = self.model.policy.predict_action_with_logprobs(obs[None].astype(np.float32), deterministic=False)
        return np.asarray(a)[0], float(np.asarray(logp).reshape(-1)[0])

    def _check(self):
        pol = self.model.policy
        keys = (pol.key, pol.noise_key)          # restored afterwards: no effect on training randomness
        alpha = float(np.asarray(self.model.current_entropy_coeff()).reshape(-1)[0])
        q, soft, plain, length, level = [], [], [], [], None
        for k in range(self.episodes):
            obs, info = self.env.reset(seed=self.seed * 100_003 + self.num_timesteps + k)
            level = info.get("fatigue_level", level)
            a, _ = self._sample(obs)
            qs = np.asarray(self.model.predict_critic(obs[None].astype(np.float32), a[None].astype(np.float32)))
            q.append(float(qs.mean()))           # mean over the critics, as in the authors' bias check
            g_soft = g = 0.0
            disc, t = 1.0, 0
            while True:
                obs, r, term, trunc, _ = self.env.step(a)
                g += disc * float(r)
                g_soft += disc * float(r)
                t += 1
                if term or trunc:
                    break
                disc *= GAMMA
                a, logp = self._sample(obs)
                g_soft -= disc * alpha * logp    # entropy bonus of the next action, as in the soft Q target
            soft.append(g_soft)
            plain.append(g)
            length.append(t)
        pol.key, pol.noise_key = keys
        for name, v in (("timesteps", self.num_timesteps), ("fatigue_level", level), ("q_estimate", q),
                        ("soft_return", soft), ("return_", plain), ("episode_length", length), ("alpha", alpha)):
            self.rows[name].append(v)
        np.savez(self.out_path, **{k: np.asarray(v, dtype=float) for k, v in self.rows.items()})

    def _on_step(self):
        if self.num_timesteps == 1 or self.num_timesteps % self.every == 0:
            self._check()
        return True


def make_callback(env_id, seed):
    return ValueEstimateCallback(env_id, seed)
