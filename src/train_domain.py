#!/usr/bin/env python3
"""
PPO training script for the SAT DAC domain.

Usage:
    python src/train_domain.py --domain sat --timesteps 200000
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def make_sat_env(benchmark_dir, split, seed, max_steps, reward_type):
    from domains.sat.gym_env import SATDACEnv
    bench_path = Path(benchmark_dir)
    split_file = bench_path / "split.json"
    if split_file.exists():
        with open(split_file) as f:
            splits = json.load(f)
        instance_paths = [str(bench_path / p) for p in splits.get(split, splits.get("train", []))]
    else:
        instance_paths = sorted(str(p) for p in bench_path.glob("**/*.cnf"))
    return SATDACEnv(
        instance_paths=instance_paths,
        max_steps=max_steps,
        checkpoint_interval=1000,
        max_flips=100000,
        reward_type=reward_type,
        seed=seed,
    )


DOMAIN_CONFIGS = {
    "sat": {
        "benchmark_subdir": "sat",
        "make_env": make_sat_env,
        "default_timesteps": 200000,
        "default_reward": "shaped",
        "default_max_steps": 50,
    },
}


def train(args):
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, CallbackList

    domain_cfg = DOMAIN_CONFIGS[args.domain]
    total_timesteps = args.timesteps if args.timesteps is not None else domain_cfg["default_timesteps"]
    reward_type = args.reward if args.reward is not None else domain_cfg["default_reward"]
    max_steps = args.max_steps if args.max_steps is not None else domain_cfg["default_max_steps"]
    seed = args.seed

    benchmark_dir = str(PROJECT_ROOT / "data" / "benchmarks" / domain_cfg["benchmark_subdir"])

    print("=" * 60)
    print(f"DAC Training — Domain: {args.domain.upper()}")
    print("=" * 60)
    print(f"Timesteps: {total_timesteps}")
    print(f"Seed: {seed}")
    print(f"Reward: {reward_type}")
    print(f"Max steps/episode: {max_steps}")
    print()

    make_env = domain_cfg["make_env"]
    train_env = Monitor(make_env(benchmark_dir, "train", seed, max_steps, reward_type))
    eval_env = Monitor(make_env(benchmark_dir, "validation", seed + 1000, max_steps, reward_type))

    run_name = f"{args.domain}_ppo_{datetime.now().strftime('%Y%m%d_%H%M%S')}_s{seed}"
    log_dir = PROJECT_ROOT / "data" / "results" / run_name
    log_dir.mkdir(parents=True, exist_ok=True)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(log_dir / "best_model"),
        log_path=str(log_dir / "eval_logs"),
        eval_freq=max(total_timesteps // 20, 1000),
        n_eval_episodes=5,
        deterministic=True,
    )
    checkpoint_callback = CheckpointCallback(
        save_freq=max(total_timesteps // 10, 5000),
        save_path=str(log_dir / "checkpoints"),
        name_prefix=f"{args.domain}_ppo",
    )

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        seed=seed,
        tensorboard_log=str(log_dir / "tb_logs"),
    )

    print(f"Output: {log_dir}")
    print("Starting training...")
    print()

    model.learn(
        total_timesteps=total_timesteps,
        callback=CallbackList([eval_callback, checkpoint_callback]),
        progress_bar=True,
    )

    final_path = log_dir / "final_model"
    model.save(str(final_path))

    with open(log_dir / "config.json", "w") as f:
        json.dump({
            "domain": args.domain,
            "total_timesteps": total_timesteps,
            "seed": seed,
            "reward_type": reward_type,
            "max_steps": max_steps,
            "run_name": run_name,
        }, f, indent=2)

    print(f"\nTraining complete. Model: {final_path}")
    return str(log_dir)


def main():
    parser = argparse.ArgumentParser(description="Train PPO for SAT DAC")
    parser.add_argument("--domain", required=True, choices=["sat"])
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reward", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
