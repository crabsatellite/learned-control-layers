# Reproduction Guide

Step-by-step instructions to reproduce all results from the paper.

The paper validates the control-layer architecture on two domains. This guide covers both.

## SAT Domain (WalkSAT)

### Prerequisites

- Python 3.10+
- No C/C++ compiler needed (pure Python WalkSAT solver)

```bash
pip install -r requirements.txt
```

### Stage 1: Verify Benchmarks

90 random 3-SAT instances at the phase transition (clause-to-variable ratio 4.267) are included in `data/benchmarks/sat/`:
- 30 instances with 50 variables (v50)
- 30 instances with 100 variables (v100)
- 30 instances with 200 variables (v200)

Train/validation/test split (63/12/15) is recorded in `data/benchmarks/sat/split.json`.

To regenerate from scratch:

```bash
python src/domains/sat/generate_instances.py
```

### Stage 2: Train PPO Controller (~1 hour per seed)

```bash
python src/train_domain.py --domain sat --timesteps 200000 --seed 42
python src/train_domain.py --domain sat --timesteps 200000 --seed 123
python src/train_domain.py --domain sat --timesteps 200000 --seed 999
```

Trained models are saved to `data/results/sat_ppo_<timestamp>_s<seed>/`.

Pre-trained models from the paper are included in `data/results/sat_ppo_*/`.

### Stage 3: Evaluate (~10 minutes)

```bash
python src/eval_domain.py --domain sat \
    --model data/results/sat_ppo_*/best_model/best_model.zip
```

This compares PPO against 5 static baselines (walksat_default, low_noise, high_noise, probsat, balanced) using:
- 5 evaluation seeds per instance
- Wilcoxon signed-rank test (one-sided, PPO < baseline)

### Validation Criteria

Results are valid if:
1. PPO achieves statistically significant improvement over suboptimal baselines (Wilcoxon p < 0.05)
2. Multiple training seeds produce consistent rankings

---

## MaxSAT Domain (NuWLS)

The MaxSAT code is in `archive/`. It requires compilation of the NuWLS C++ solver.

### Prerequisites

- Python 3.10+
- C++ compiler: g++ (Linux/Mac) or MSVC (Windows)

### Stage 1: Compile NuWLS-DAC Solver

```bash
cd data/solvers/NuWLS/NuWLS-dac
make          # Linux/Mac
cd ../../../..
```

Windows: use `cl.exe /O2 /EHsc pms.cpp /Fe:nuwls-dac.exe` in Developer Command Prompt.

### Stage 2: Verify Benchmarks

MaxSAT benchmarks are in `data/benchmarks/generated/` (100 phase-transition WCNF instances).

The train/test split is in `data/results/experiment_train_test_split.json` (84 train / 18 val / 18 test).

### Stage 3: Train and Evaluate (~4 hours)

```bash
python archive/train_500k.py
```

This trains 3 PPO models (seeds 42, 123, 999) for 500K timesteps each.

Pre-trained MaxSAT models are in `data/results/ppo_csolver_500k/`.

### Stage 4: Ablation and Transfer Experiments

```bash
python archive/ablation_study.py            # State/action feature ablation
python archive/checkpoint_sensitivity.py    # Checkpoint interval sensitivity
python archive/oracle_schedule.py           # Oracle schedule comparison
python archive/scale_experiment.py          # Zero-shot scale transfer
python archive/cross_solver_transfer.py     # Cross-solver transfer
```

All MaxSAT result files are in `data/results/` as JSON.

### Validation Criteria

Results are valid if:
1. PPO achieves statistically significant improvement over random (Wilcoxon p < 0.05)
2. Scale transfer shows improvement at v200 and v500
3. Cross-solver transfer fails (policy is solver-specific)

---

## Hardware Notes

- **CPU**: Any modern multi-core CPU (paper uses i7-12700K).
- **Memory**: ~4 GB RAM sufficient.
- **GPU**: Not required (PPO MLP policy is CPU-only).
- **Non-determinism**: Results are seeded and reproducible on the same platform. Cross-platform variation is possible due to floating-point differences.

## Result Files

All experimental evidence is stored as JSON in `data/results/`:

### MaxSAT Results

| File | Paper Section |
|------|--------------|
| `csolver_500k_multiseed.json` | Main results (Table 5, 6) |
| `ablation_study.json` | State/action ablation (Table 7) |
| `checkpoint_sensitivity.json` | Checkpoint sensitivity (Table 9) |
| `oracle_schedules.json` | Oracle schedules (Table 10) |
| `difficulty_analysis.json` | Difficulty analysis (Table 11) |
| `scale_experiment.json` | Scale transfer (Table 13) |
| `experiment_bo_ablation_conditioning.json` | BO baseline (Table 14) |
| `cross_solver_transfer.json` | Cross-solver transfer (Table 16) |

### SAT Results

| File | Paper Section |
|------|--------------|
| `sat_eval_*/results.json` | SAT evaluation (Section 5.7) |
| `sat_ppo_*/` | Trained SAT PPO models |
