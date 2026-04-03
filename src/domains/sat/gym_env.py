"""
Gymnasium environment for Dynamic Algorithm Configuration of WalkSAT for SAT.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, List

from domains.sat.solver import WalkSATSolver, SATState, SATParams


class SATDACEnv(gym.Env):
    """
    SAT Dynamic Algorithm Configuration Environment.

    Observation: Search state features (normalized to [0, 1])
    Action: WalkSAT parameter adjustments
    Reward: Reduction in unsatisfied clause count

    Episode = one solver run on one SAT instance.
    """

    metadata = {"render_modes": ["human"]}

    FEATURE_NAMES = [
        "step_fraction",       # Current step / max steps
        "unsat_normalized",    # Unsat clauses / total clauses
        "improvement",         # Change in unsat fraction this checkpoint
        "best_unsat_norm",     # Best unsat found / total clauses
        "plateau_fraction",    # Plateau length / max steps
        "avg_make_norm",       # Normalized average make count
        "avg_break_norm",      # Normalized average break count
        "flip_rate_norm",      # Normalized flip count
    ]

    def __init__(
        self,
        instance_paths: List[str],
        max_steps: int = 50,
        checkpoint_interval: int = 1000,
        max_flips: int = 100000,
        reward_type: str = "unsat_improvement",
        seed: int = 42,
    ):
        super().__init__()

        self.instance_paths = list(instance_paths)
        self.max_steps = max_steps
        self.reward_type = reward_type
        self._seed = seed

        self.solver = WalkSATSolver(
            checkpoint_interval=checkpoint_interval,
            max_flips=max_flips,
            seed=seed,
        )

        self.n_features = len(self.FEATURE_NAMES)

        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(self.n_features,),
            dtype=np.float32
        )

        # Action space: 2 continuous parameters mapped to solver ranges
        self.action_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(2,),
            dtype=np.float32
        )

        self._current_instance_idx = 0
        self._step_count = 0
        self._initial_unsat = 1
        self._prev_unsat = 1
        self._best_unsat = float('inf')
        self._state: Optional[SATState] = None
        self._rng = np.random.default_rng(seed)

    def reset(self, seed=None, options=None):
        # Intentionally not calling super().reset() — this env manages its own RNG
        # via self._rng and does not use Gymnasium's self.np_random.
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if self._current_instance_idx >= len(self.instance_paths):
            self._current_instance_idx = 0
            self._rng.shuffle(self.instance_paths)

        instance_path = self.instance_paths[self._current_instance_idx]
        self._current_instance_idx += 1

        self._state = self.solver.start(instance_path)

        self._step_count = 0
        self._initial_unsat = max(self._state.num_unsat, 1)
        self._prev_unsat = self._state.num_unsat
        self._best_unsat = self._state.num_unsat

        obs = self._extract_features(self._state)
        info = {"instance": instance_path, "initial_unsat": self._initial_unsat}
        return obs, info

    def step(self, action):
        self._step_count += 1
        params = self._decode_action(action)
        self._state = self.solver.step(params)

        current_unsat = self._state.num_unsat
        is_new_best = current_unsat < self._best_unsat
        reward = self._compute_reward(self._state, is_new_best)

        if current_unsat < self._best_unsat:
            self._best_unsat = current_unsat
        # Note: _prev_unsat is updated before _extract_features, so the observation's
        # improvement feature (index 2) is always 0. This is the behavior the trained
        # models were trained under — do not reorder without retraining.
        self._prev_unsat = current_unsat

        terminated = self._state.done or current_unsat == 0
        truncated = self._step_count >= self.max_steps

        obs = self._extract_features(self._state)
        info = {
            "num_unsat": current_unsat,
            "best_unsat": self._best_unsat,
            "step": self._step_count,
            "params": {"noise_prob": params.noise_prob, "break_weight": params.break_weight},
        }

        return obs, reward, terminated, truncated, info

    def _decode_action(self, action: np.ndarray) -> SATParams:
        """Map continuous action [-1, 1]^2 to solver parameter ranges."""
        action = np.clip(action, -1.0, 1.0)
        noise_prob = self._linear_map(action[0], 0.0, 1.0)
        break_weight = self._linear_map(action[1], 0.1, 5.0)
        return SATParams(noise_prob=noise_prob, break_weight=break_weight)

    @staticmethod
    def _linear_map(x: float, low: float, high: float) -> float:
        return low + (x + 1.0) * 0.5 * (high - low)

    def _extract_features(self, state: SATState) -> np.ndarray:
        features = np.zeros(self.n_features, dtype=np.float32)
        features[0] = self._step_count / max(self.max_steps, 1)
        features[1] = state.num_unsat / max(state.total_clauses, 1)
        features[2] = max(0, (self._prev_unsat - state.num_unsat) / max(self._initial_unsat, 1))
        features[3] = self._best_unsat / max(state.total_clauses, 1)
        features[4] = min(state.plateau_length / max(self.max_steps, 1), 1.0)
        features[5] = min(state.avg_make / 10.0, 1.0)
        features[6] = min(state.avg_break / 10.0, 1.0)
        features[7] = min(state.flip_count / max(self.solver.max_flips, 1), 1.0)
        return np.clip(features, 0.0, 1.0)

    def _compute_reward(self, state: SATState, is_new_best: bool = False) -> float:
        if self.reward_type == "unsat_improvement":
            improvement = (self._prev_unsat - state.num_unsat) / max(self._initial_unsat, 1)
            return float(np.clip(improvement, -1.0, 1.0))
        elif self.reward_type == "shaped":
            improvement = (self._prev_unsat - state.num_unsat) / max(self._initial_unsat, 1)
            best_bonus = 0.05 if is_new_best else 0.0
            solved_bonus = 0.5 if state.num_unsat == 0 else 0.0
            return float(np.clip(improvement + best_bonus + solved_bonus, -1.0, 1.0))
        else:
            raise ValueError(f"Unknown reward type: {self.reward_type}")

    def render(self):
        if self._state is not None:
            print(f"Step {self._step_count}/{self.max_steps} | "
                  f"Unsat: {self._state.num_unsat}/{self._state.total_clauses} | "
                  f"Best: {self._best_unsat}")

    def close(self):
        self.solver.close()
