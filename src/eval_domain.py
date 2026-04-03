#!/usr/bin/env python3
"""
Multi-seed evaluation for the SAT DAC domain.

Compares PPO policy against static baselines with statistical tests.

Usage:
    python src/eval_domain.py --domain sat --model data/results/sat_ppo_*/best_model/best_model.zip
"""

import argparse
import json
import os
import sys
import time
import numpy as np
from pathlib import Path
from collections import defaultdict
from datetime import datetime

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def run_sat_static(instance_path, config, seed, max_flips, checkpoint_interval, max_steps):
    """Run WalkSAT with static params. Returns best unsat count."""
    from domains.sat.solver import WalkSATSolver, SATParams
    solver = WalkSATSolver(checkpoint_interval=checkpoint_interval, max_flips=max_flips, seed=seed)
    state = solver.start(instance_path)
    params = SATParams(noise_prob=config.noise_prob, break_weight=config.break_weight)
    for _ in range(max_steps):
        state = solver.step(params)
        if state.done:
            break
    solver.close()
    return state.best_unsat


def run_sat_ppo(instance_path, model, seed, max_flips, checkpoint_interval, max_steps):
    """Run PPO on SAT instance. Returns best unsat count."""
    from domains.sat.gym_env import SATDACEnv
    env = SATDACEnv(
        instance_paths=[instance_path],
        max_steps=max_steps,
        checkpoint_interval=checkpoint_interval,
        max_flips=max_flips,
        reward_type="shaped",
        seed=seed,
    )
    obs, info = env.reset()
    best_unsat = float('inf')
    for _ in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if "best_unsat" in info and info["best_unsat"] < best_unsat:
            best_unsat = info["best_unsat"]
        if terminated or truncated:
            break
    env.close()
    return best_unsat if best_unsat < float('inf') else info.get("best_unsat", float('inf'))


def evaluate(args):
    from scipy.stats import wilcoxon

    domain = args.domain
    seeds = args.seeds
    max_steps = args.max_steps

    bench_dir = Path(args.benchmark_dir or str(PROJECT_ROOT / "data" / "benchmarks" / "sat"))

    split_file = bench_dir / "split.json"
    if split_file.exists():
        with open(split_file) as f:
            splits = json.load(f)
        instances = [str(bench_dir / p) for p in splits.get("test", [])]
    else:
        instances = sorted(str(p) for p in bench_dir.glob("**/*.cnf"))

    print("=" * 70)
    print(f"DAC Evaluation — Domain: {domain.upper()}")
    print("=" * 70)
    print(f"Instances: {len(instances)}")
    print(f"Seeds: {seeds}")
    print(f"Max steps: {max_steps}")

    from domains.sat.baselines import BASELINE_CONFIGS
    checkpoint_interval = 1000
    max_flips = 100000

    # Load PPO model
    ppo_model = None
    if args.model and os.path.exists(args.model):
        from stable_baselines3 import PPO
        ppo_model = PPO.load(args.model)
        print(f"Loaded model: {args.model}")

    policies = list(BASELINE_CONFIGS.keys())
    if ppo_model:
        policies.append("ppo")

    # Run evaluations
    results = {p: defaultdict(list) for p in policies}
    total_runs = len(instances) * len(seeds) * len(policies)
    run_count = 0
    t0 = time.time()

    for i, inst in enumerate(instances):
        inst_name = os.path.basename(inst)
        if (i + 1) % 5 == 0 or i == 0:
            elapsed = time.time() - t0
            eta = (elapsed / max(run_count, 1)) * (total_runs - run_count) if run_count > 0 else 0
            print(f"\n[{i+1}/{len(instances)}] {inst_name[:50]}  (ETA: {eta:.0f}s)")

        for seed in seeds:
            for cfg_name, cfg in BASELINE_CONFIGS.items():
                cost = run_sat_static(inst, cfg, seed, max_flips, checkpoint_interval, max_steps)
                results[cfg_name][inst].append(cost)
                run_count += 1

            if ppo_model:
                cost = run_sat_ppo(inst, ppo_model, seed, max_flips, checkpoint_interval, max_steps)
                results["ppo"][inst].append(cost)
                run_count += 1

    # === Analysis ===
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    # Per-policy stats
    policy_stats = {}
    for p in policies:
        all_costs = []
        for inst in instances:
            for c in results[p][inst]:
                if c is not None and c < float('inf'):
                    all_costs.append(c)
        mean_val = np.mean(all_costs) if all_costs else float('inf')
        median_val = np.median(all_costs) if all_costs else float('inf')
        policy_stats[p] = {"mean": float(mean_val), "median": float(median_val), "n": len(all_costs)}

    print(f"\n{'Policy':<18} {'Mean Unsat':>15} {'Median Unsat':>15} {'N':>6}")
    print("-" * 60)
    for p in policies:
        s = policy_stats[p]
        print(f"{p:<18} {s['mean']:>15.2f} {s['median']:>15.2f} {s['n']:>6}")

    # Per-instance mean (over seeds)
    inst_means = {p: {} for p in policies}
    for p in policies:
        for inst in instances:
            vals = [c for c in results[p][inst] if c is not None and c < float('inf')]
            inst_means[p][inst] = np.mean(vals) if vals else float('inf')

    # Wins
    wins = {p: 0 for p in policies}
    comparable = [inst for inst in instances
                  if all(inst_means[p][inst] < float('inf') for p in policies)]
    for inst in comparable:
        best = min(inst_means[p][inst] for p in policies)
        for p in policies:
            if abs(inst_means[p][inst] - best) < 0.5:
                wins[p] += 1

    print(f"\nWins (on {len(comparable)} comparable instances):")
    for p in policies:
        print(f"  {p:<18}: {wins[p]}")

    # Statistical tests: PPO vs each baseline (one-sided: PPO < baseline)
    if ppo_model and comparable:
        print(f"\nWilcoxon signed-rank (PPO vs baselines):")
        for cfg_name in BASELINE_CONFIGS:
            ppo_vals = [inst_means["ppo"][inst] for inst in comparable]
            cfg_vals = [inst_means[cfg_name][inst] for inst in comparable]
            diffs = [p - c for p, c in zip(ppo_vals, cfg_vals) if abs(p - c) > 0.01]
            if len(diffs) >= 5:
                stat, p_val = wilcoxon(diffs, alternative="less")
                ppo_better = sum(1 for d in diffs if d < 0)
                cfg_better = sum(1 for d in diffs if d > 0)
                sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""
                print(f"  PPO vs {cfg_name:<14}: W={stat:.0f}, p={p_val:.4f} {sig}"
                      f"  (PPO wins: {ppo_better}, {cfg_name} wins: {cfg_better})")
            else:
                print(f"  PPO vs {cfg_name:<14}: too few differences ({len(diffs)})")

    # Save
    output_dir = PROJECT_ROOT / "data" / "results" / f"{domain}_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = {
        "domain": domain,
        "metadata": {"seeds": seeds, "max_steps": max_steps, "n_instances": len(instances),
                      "n_comparable": len(comparable), "model": args.model},
        "policy_stats": policy_stats,
        "wins": wins,
        "per_instance": {
            p: {os.path.basename(inst): results[p][inst] for inst in instances}
            for p in policies
        },
    }
    def sanitize(obj):
        """Replace inf/nan with None for valid JSON."""
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize(v) for v in obj]
        if isinstance(obj, float) and (obj != obj or obj == float('inf') or obj == float('-inf')):
            return None
        return obj

    with open(output_dir / "results.json", "w") as f:
        json.dump(sanitize(output), f, indent=2, default=str)
    print(f"\nResults saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate SAT DAC policies")
    parser.add_argument("--domain", required=True, choices=["sat"])
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--benchmark-dir", type=str, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--max_steps", type=int, default=50)
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
