# Archive — MaxSAT Domain (NuWLS)

These files implement the MaxSAT domain of the control-layer architecture. They wrap the NuWLS C++ solver with a checkpoint DAC protocol and include all MaxSAT-specific experiments.

**These scripts are functional** but are not the active development codebase. The SAT domain in `src/domains/sat/` is the actively maintained implementation.

## Files

| Script | Description |
|--------|-------------|
| `train_500k.py` | Main training: 3 seeds x 500K steps PPO |
| `smoke_test.py` | Verify solver binary and DAC protocol |
| `ablation_study.py` | State/action feature ablation |
| `checkpoint_sensitivity.py` | Checkpoint interval sensitivity |
| `oracle_schedule.py` | Oracle parameter schedule comparison |
| `scale_experiment.py` | Zero-shot transfer to v200/v500 |
| `cross_solver_transfer.py` | Cross-solver transfer (NuWLS -> USW-LS) |
| `experiment_bo_ablation_conditioning.py` | Bayesian optimization baseline |
| `difficulty_analysis.py` | Per-instance difficulty analysis |
| `generate_instances.py` | Phase-transition MaxSAT instance generator |
| `gym_env.py` | Gymnasium environment for NuWLS-DAC |
| `solver_wrapper.py` | NuWLS C++ subprocess interface |
| `configs.py` | Shared configuration utilities |
| `evaluation.py` | Shared evaluation and statistical testing |
| `visualize_policy.py` | Policy trajectory visualization |
| `mse_transfer.py` | MSE transfer experiments |

## Prerequisites

These scripts require the compiled NuWLS-DAC binary at `data/solvers/NuWLS/NuWLS-dac/nuwls-dac`.

## Results

All MaxSAT results are stored in `data/results/` as JSON files. Pre-trained models are in `data/results/ppo_csolver_500k/`.
