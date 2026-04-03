# Reproduction Guide

Step-by-step instructions to reproduce all SAT results from the paper.

## Prerequisites

- Python 3.10+
- No C/C++ compiler needed (pure Python WalkSAT solver)

```bash
pip install -r requirements.txt
```

## Stage 1: Verify Benchmarks

90 random 3-SAT instances at the phase transition (clause-to-variable ratio 4.267) are included in `data/benchmarks/sat/`:
- 30 instances with 50 variables (v50)
- 30 instances with 100 variables (v100)
- 30 instances with 200 variables (v200)

Train/validation/test split (63/12/15) is recorded in `data/benchmarks/sat/split.json`.

To regenerate from scratch:

```bash
python src/domains/sat/generate_instances.py
```

## Stage 2: Train PPO Controller (~1 hour per seed)

```bash
# Single seed
python src/train_domain.py --domain sat --timesteps 200000 --seed 42

# Multiple seeds (as in the paper)
python src/train_domain.py --domain sat --timesteps 200000 --seed 42
python src/train_domain.py --domain sat --timesteps 200000 --seed 123
python src/train_domain.py --domain sat --timesteps 200000 --seed 999
```

Trained models are saved to `data/results/sat_ppo_<timestamp>_s<seed>/`.

## Stage 3: Evaluate (~10 minutes)

```bash
python src/eval_domain.py --domain sat \
    --model data/results/sat_ppo_*/best_model/best_model.zip
```

This compares PPO against 5 static baselines (walksat_default, low_noise, high_noise, probsat, balanced) using:
- 5 evaluation seeds per instance
- Wilcoxon signed-rank test (one-sided, PPO < baseline)

## Validation Criteria

Results are valid if:
1. PPO achieves statistically significant improvement over suboptimal baselines (Wilcoxon p < 0.05)
2. Multiple training seeds produce consistent rankings

## Hardware Notes

- **CPU**: Any modern multi-core CPU.
- **Memory**: ~2 GB RAM sufficient.
- **GPU**: Not required (PPO MLP policy is CPU-only).
- **Non-determinism**: Results are seeded and reproducible on the same platform. Cross-platform variation is possible due to floating-point differences.
