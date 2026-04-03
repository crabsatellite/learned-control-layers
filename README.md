# Learned Control Layers for Combinatorial Local Search

This repository contains code, benchmarks, and trained models for RL-based Dynamic Algorithm Configuration (DAC) of SAT local search solvers.

## What This Is

- **DAC (Dynamic Algorithm Configuration)**: Adjust solver parameters *during* solving based on search state, not just before solving
- **Control Layer**: An external PPO controller observes WalkSAT search state every 1,000 flips and adjusts 2 parameters (noise probability, break weight)
- **Key Finding**: The learned policy discovers an explore-then-exploit noise schedule

## Repository Structure

```
maxsat-dac/
├── src/
│   ├── train_domain.py               # PPO training script
│   ├── eval_domain.py                # Evaluation with statistical tests
│   └── domains/sat/
│       ├── solver.py                 # WalkSAT solver with checkpoint protocol
│       ├── gym_env.py                # Gymnasium DAC environment (8 features, 2 actions)
│       ├── baselines.py              # 5 static baseline configurations
│       └── generate_instances.py     # Phase-transition 3-SAT instance generator
├── data/
│   ├── benchmarks/sat/               # 90 CNF instances (v50/v100/v200) + split.json
│   └── results/                      # Trained models and evaluation results
├── archive/                          # Legacy MaxSAT-only code (unmaintained)
├── configs/sat.json                  # SAT domain configuration reference
├── requirements.txt                  # Python dependencies
└── REPRODUCE.md                      # Step-by-step reproduction guide
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate benchmark instances (or use included ones)
python src/domains/sat/generate_instances.py

# Train PPO controller
python src/train_domain.py --domain sat --timesteps 200000

# Evaluate against baselines
python src/eval_domain.py --domain sat --model data/results/sat_ppo_*/best_model/best_model.zip
```

No external solver compilation is needed -- the WalkSAT solver is implemented in pure Python.

See [REPRODUCE.md](REPRODUCE.md) for detailed reproduction instructions.

## Requirements

- Python 3.10+
- No C/C++ compiler needed (pure Python solver)
- ~1 hour for training (200K steps)

## Paper

*Learned Control Layers for Combinatorial Local Search*
Alex Chengyu Li, 2026

## Citation

```bibtex
@misc{li2026controllayers,
  author    = {Li, Alex Chengyu},
  title     = {Learned Control Layers for Combinatorial Local Search},
  year      = {2026},
  note      = {Preprint}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
