#!/usr/bin/env python3
"""One-click setup: install deps and generate benchmarks."""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent


def install_deps():
    """Install Python dependencies."""
    print("=== Installing Python dependencies ===")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-r",
        str(PROJECT_ROOT / "requirements.txt")
    ])


def setup_benchmarks():
    """Generate SAT benchmark instances."""
    bench_dir = PROJECT_ROOT / "data" / "benchmarks" / "sat"
    if list(bench_dir.glob("*.cnf")):
        print("=== Benchmarks already exist ===")
        print(f"  {len(list(bench_dir.glob('*.cnf')))} CNF files in {bench_dir}")
    else:
        print("=== Generating SAT benchmark instances ===")
        subprocess.check_call([
            sys.executable, str(PROJECT_ROOT / "src" / "domains" / "sat" / "generate_instances.py")
        ])


def main():
    print("=" * 60)
    print("Learned Control Layers — Project Setup")
    print("=" * 60)
    print()

    install_deps()
    print()
    setup_benchmarks()

    print()
    print("=" * 60)
    print("Setup complete!")
    print("Next steps:")
    print("  1. Train: python src/train_domain.py --domain sat")
    print("  2. Evaluate: python src/eval_domain.py --domain sat --model <path>")
    print("=" * 60)


if __name__ == "__main__":
    main()
