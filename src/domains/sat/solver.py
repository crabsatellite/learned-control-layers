"""
WalkSAT local search solver with checkpoint protocol for DAC.

Implements WalkSAT/SKC (Selman, Kautz, Cohen) with configurable parameters:
  - noise_prob: probability of random walk (vs greedy flip)
  - break_weight: weight for break count in variable scoring

Checkpoint protocol for DAC:
  Every N flips, solver pauses and reports state. Controller sends new
  parameters. Solver continues with updated parameters.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class SATState:
    """State reported at each checkpoint."""
    step: int = 0
    num_unsat: int = 0
    total_clauses: int = 1
    num_vars: int = 1
    unsat_frac: float = 1.0
    improvement: float = 0.0
    flip_count: int = 0
    plateau_length: int = 0
    avg_make: float = 0.0
    avg_break: float = 0.0
    done: bool = False
    best_unsat: int = 0


@dataclass
class SATParams:
    """Parameters the RL agent can adjust."""
    noise_prob: float = 0.57     # Random walk probability (WalkSAT default)
    break_weight: float = 1.0    # Weight for break count in scoring


class WalkSATSolver:
    """
    WalkSAT solver with checkpoint-based DAC interface.

    Algorithm per flip:
      1. Pick a random unsatisfied clause
      2. With probability noise_prob: flip a random variable in that clause
         Otherwise: flip the variable that minimizes break count
         (weighted by break_weight)
    """

    def __init__(self, checkpoint_interval: int = 1000, max_flips: int = 100000, seed: int = 42):
        self.checkpoint_interval = checkpoint_interval
        self.max_flips = max_flips
        self._rng = np.random.default_rng(seed)

        # Problem data
        self._num_vars = 0
        self._num_clauses = 0
        self._clauses: List[List[int]] = []

        # Search state
        self._assignment: Optional[np.ndarray] = None
        self._clause_sat_count: Optional[np.ndarray] = None
        self._unsat_clauses: set = set()

        # Tracking
        self._total_flips = 0
        self._best_unsat = float('inf')
        self._prev_unsat = 0
        self._plateau = 0
        self._done = False

        # Current params
        self._params = SATParams()

    def start(self, instance_path: str) -> SATState:
        """Load instance and initialize search."""
        self._load_cnf(instance_path)
        self._initialize_assignment()
        self._total_flips = 0
        self._best_unsat = len(self._unsat_clauses)
        self._prev_unsat = self._best_unsat
        self._plateau = 0
        self._done = False
        return self._get_state()

    def step(self, params: SATParams) -> SATState:
        """Run checkpoint_interval flips with given parameters, return new state."""
        if self._done:
            return self._get_state()

        self._params = params

        for _ in range(self.checkpoint_interval):
            if not self._unsat_clauses:
                self._done = True
                break
            if self._total_flips >= self.max_flips:
                self._done = True
                break

            self._flip_one()
            self._total_flips += 1

        # Update tracking
        current_unsat = len(self._unsat_clauses)
        if current_unsat < self._best_unsat:
            self._best_unsat = current_unsat
            self._plateau = 0
        else:
            self._plateau += 1

        state = self._get_state()
        self._prev_unsat = current_unsat
        return state

    def close(self):
        """Clean up."""
        pass

    def _load_cnf(self, path: str):
        """Load a DIMACS CNF file."""
        self._clauses = []
        self._num_vars = 0
        self._num_clauses = 0

        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('c'):
                    continue
                if line.startswith('p'):
                    parts = line.split()
                    self._num_vars = int(parts[2])
                    self._num_clauses = int(parts[3])
                    continue
                # Clause line
                lits = [int(x) for x in line.split()]
                if lits and lits[-1] == 0:
                    lits = lits[:-1]
                if lits:
                    self._clauses.append(lits)

        self._num_clauses = len(self._clauses)

    def _initialize_assignment(self):
        """Random initial assignment."""
        # assignment[i] = True/False for variable i+1
        self._assignment = self._rng.random(self._num_vars) < 0.5

        # Build occurrence lists for efficient updates
        self._pos_occ = [[] for _ in range(self._num_vars)]  # clauses where var appears positive
        self._neg_occ = [[] for _ in range(self._num_vars)]  # clauses where var appears negative

        for ci, clause in enumerate(self._clauses):
            for lit in clause:
                var_idx = abs(lit) - 1
                if lit > 0:
                    self._pos_occ[var_idx].append(ci)
                else:
                    self._neg_occ[var_idx].append(ci)

        # Count satisfied literals per clause
        self._clause_sat_count = np.zeros(self._num_clauses, dtype=np.int32)
        for ci, clause in enumerate(self._clauses):
            for lit in clause:
                var_idx = abs(lit) - 1
                if (lit > 0 and self._assignment[var_idx]) or \
                   (lit < 0 and not self._assignment[var_idx]):
                    self._clause_sat_count[ci] += 1

        self._unsat_clauses = set(
            ci for ci in range(self._num_clauses) if self._clause_sat_count[ci] == 0
        )

    def _flip_one(self):
        """Perform one WalkSAT flip."""
        if not self._unsat_clauses:
            return

        # Pick random unsatisfied clause
        unsat_list = list(self._unsat_clauses)
        clause_idx = unsat_list[self._rng.integers(len(unsat_list))]
        clause = self._clauses[clause_idx]

        # Get variables in this clause
        var_indices = [abs(lit) - 1 for lit in clause]

        if self._rng.random() < self._params.noise_prob:
            # Random walk: flip random variable in clause
            flip_var = var_indices[self._rng.integers(len(var_indices))]
        else:
            # Greedy: flip variable with minimum weighted break count
            best_var = var_indices[0]
            best_score = float('inf')
            for var_idx in var_indices:
                bc = self._break_count(var_idx)
                score = bc * self._params.break_weight
                if score < best_score or (score == best_score and self._rng.random() < 0.5):
                    best_score = score
                    best_var = var_idx
            flip_var = best_var

        # Execute flip
        self._do_flip(flip_var)

    def _break_count(self, var_idx: int) -> int:
        """Count clauses that become unsatisfied if var is flipped."""
        count = 0
        if self._assignment[var_idx]:
            # Currently True -> will become False
            # Breaks clauses where this var is the only satisfying literal (positive)
            for ci in self._pos_occ[var_idx]:
                if self._clause_sat_count[ci] == 1:
                    count += 1
        else:
            # Currently False -> will become True
            # Breaks clauses where this var is the only satisfying literal (negative)
            for ci in self._neg_occ[var_idx]:
                if self._clause_sat_count[ci] == 1:
                    count += 1
        return count

    def _make_count(self, var_idx: int) -> int:
        """Count clauses that become satisfied if var is flipped."""
        count = 0
        if self._assignment[var_idx]:
            # Currently True -> will become False
            # Makes clauses where var appears negative and clause is unsat
            for ci in self._neg_occ[var_idx]:
                if self._clause_sat_count[ci] == 0:
                    count += 1
        else:
            # Currently False -> will become True
            # Makes clauses where var appears positive and clause is unsat
            for ci in self._pos_occ[var_idx]:
                if self._clause_sat_count[ci] == 0:
                    count += 1
        return count

    def _do_flip(self, var_idx: int):
        """Flip variable and update data structures."""
        was_true = self._assignment[var_idx]
        self._assignment[var_idx] = not was_true

        if was_true:
            # True -> False: positive occurrences lose a sat literal, negative gain one
            for ci in self._pos_occ[var_idx]:
                self._clause_sat_count[ci] -= 1
                if self._clause_sat_count[ci] == 0:
                    self._unsat_clauses.add(ci)
            for ci in self._neg_occ[var_idx]:
                if self._clause_sat_count[ci] == 0:
                    self._unsat_clauses.discard(ci)
                self._clause_sat_count[ci] += 1
        else:
            # False -> True: positive occurrences gain, negative lose
            for ci in self._pos_occ[var_idx]:
                if self._clause_sat_count[ci] == 0:
                    self._unsat_clauses.discard(ci)
                self._clause_sat_count[ci] += 1
            for ci in self._neg_occ[var_idx]:
                self._clause_sat_count[ci] -= 1
                if self._clause_sat_count[ci] == 0:
                    self._unsat_clauses.add(ci)

    def _get_state(self) -> SATState:
        """Extract current state for the controller."""
        current_unsat = len(self._unsat_clauses)

        # Compute average make/break for variables in unsatisfied clauses
        avg_make = 0.0
        avg_break = 0.0
        if self._unsat_clauses:
            vars_in_unsat = set()
            for ci in self._unsat_clauses:
                for lit in self._clauses[ci]:
                    vars_in_unsat.add(abs(lit) - 1)
            if vars_in_unsat:
                makes = [self._make_count(v) for v in vars_in_unsat]
                breaks = [self._break_count(v) for v in vars_in_unsat]
                avg_make = np.mean(makes)
                avg_break = np.mean(breaks)

        return SATState(
            step=self._total_flips // max(self.checkpoint_interval, 1),
            num_unsat=current_unsat,
            total_clauses=self._num_clauses,
            num_vars=self._num_vars,
            unsat_frac=current_unsat / max(self._num_clauses, 1),
            improvement=(self._prev_unsat - current_unsat) / max(self._num_clauses, 1),
            flip_count=self._total_flips,
            plateau_length=self._plateau,
            avg_make=avg_make,
            avg_break=avg_break,
            done=self._done,
            best_unsat=self._best_unsat,
        )
