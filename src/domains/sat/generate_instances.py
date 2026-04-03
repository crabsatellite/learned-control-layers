#!/usr/bin/env python3
"""
Generate random 3-SAT instances at the phase transition.

Phase transition for 3-SAT: clause-to-variable ratio ≈ 4.267
At this ratio, ~50% of instances are satisfiable, making them
maximally hard for local search solvers.

Output: DIMACS CNF format.
"""

import argparse
import random
from pathlib import Path

# Phase transition ratio for random 3-SAT
CLAUSE_VAR_RATIO = 4.267
CLAUSE_LENGTH = 3


def generate_clause(n_vars: int, rng: random.Random) -> list:
    """Generate a random 3-literal clause."""
    variables = rng.sample(range(1, n_vars + 1), CLAUSE_LENGTH)
    literals = [v if rng.random() < 0.5 else -v for v in variables]
    return literals


def generate_instance(n_vars: int, seed: int) -> str:
    """Generate a random 3-SAT instance in DIMACS CNF format."""
    rng = random.Random(seed)
    n_clauses = int(n_vars * CLAUSE_VAR_RATIO)

    lines = [f"p cnf {n_vars} {n_clauses}"]
    for _ in range(n_clauses):
        lits = generate_clause(n_vars, rng)
        lines.append(" ".join(str(l) for l in lits) + " 0")

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Generate random 3-SAT instances")
    parser.add_argument("--n_vars", type=int, nargs="+", default=[50, 100, 200],
                        help="Number of variables per instance size")
    parser.add_argument("--n_instances", type=int, default=30,
                        help="Number of instances per size")
    parser.add_argument("--output_dir", type=str,
                        default=str(Path(__file__).resolve().parent.parent.parent.parent
                                    / "data" / "benchmarks" / "sat"))
    parser.add_argument("--base_seed", type=int, default=54321)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for n_vars in args.n_vars:
        n_clauses = int(n_vars * CLAUSE_VAR_RATIO)
        print(f"\nGenerating {args.n_instances} 3-SAT instances: {n_vars} vars, {n_clauses} clauses")
        print(f"  Clause/var ratio: {CLAUSE_VAR_RATIO} (phase transition)")

        for i in range(args.n_instances):
            seed = args.base_seed + n_vars * 1000 + i
            content = generate_instance(n_vars, seed)
            filename = f"sat_v{n_vars}_{i:03d}.cnf"
            filepath = output_dir / filename
            with open(filepath, "w") as f:
                f.write(content)

        print(f"  Saved to {output_dir}/sat_v{n_vars}_*.cnf")

    # Write split file
    import json
    split = {"train": [], "validation": [], "test": []}
    for n_vars in args.n_vars:
        for i in range(args.n_instances):
            fname = f"sat_v{n_vars}_{i:03d}.cnf"
            if i < int(args.n_instances * 0.7):
                split["train"].append(fname)
            elif i < int(args.n_instances * 0.85):
                split["validation"].append(fname)
            else:
                split["test"].append(fname)

    with open(output_dir / "split.json", "w") as f:
        json.dump(split, f, indent=2)
    print(f"\nSplit file saved ({len(split['train'])} train / "
          f"{len(split['validation'])} val / {len(split['test'])} test)")


if __name__ == "__main__":
    main()
