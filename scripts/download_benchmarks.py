#!/usr/bin/env python3
"""
Generate SAT benchmark instances for the DAC experiments.

This script generates random 3-SAT instances at the phase transition
(clause-to-variable ratio 4.267) in DIMACS CNF format.

For the SAT domain, benchmarks are generated locally rather than downloaded.
Use src/domains/sat/generate_instances.py directly for more control.
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent


def main():
    print("=" * 60)
    print("SAT Benchmark Generation")
    print("=" * 60)
    print()
    print("Generating random 3-SAT instances at phase transition...")
    print()

    generator = PROJECT_ROOT / "src" / "domains" / "sat" / "generate_instances.py"
    subprocess.check_call([sys.executable, str(generator)])


if __name__ == "__main__":
    main()
