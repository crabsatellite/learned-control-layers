"""
Static baseline configurations for WalkSAT.

Reference values from WalkSAT literature (Selman et al., Hoos & Stützle).
"""

from dataclasses import dataclass


@dataclass
class SATStaticConfig:
    name: str
    noise_prob: float
    break_weight: float
    description: str = ""


BASELINE_CONFIGS = {
    "walksat_default": SATStaticConfig(
        name="walksat_default",
        noise_prob=0.57,
        break_weight=1.0,
        description="WalkSAT/SKC default noise probability"
    ),
    "low_noise": SATStaticConfig(
        name="low_noise",
        noise_prob=0.2,
        break_weight=1.0,
        description="Low noise - more greedy"
    ),
    "high_noise": SATStaticConfig(
        name="high_noise",
        noise_prob=0.8,
        break_weight=1.0,
        description="High noise - more random exploration"
    ),
    "probsat": SATStaticConfig(
        name="probsat",
        noise_prob=0.0,
        break_weight=2.3,
        description="probSAT-like: no random walk, high break weight (cb=2.3)"
    ),
    "balanced": SATStaticConfig(
        name="balanced",
        noise_prob=0.4,
        break_weight=1.5,
        description="Balanced noise with moderate break emphasis"
    ),
}
