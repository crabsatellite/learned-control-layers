# Which Benchmark Gains Survive Case Deletion? A Reanalysis of 54 Paired MaxSAT Outcomes

A saving on the total bill and a win on a typical instance are different outcomes. On 18 MaxSAT cases with three training runs the total falls from 24,818 to 20,093. How concentrated is that difference? Keeping the recorded ordering, no deletion of nine cases can reverse the sign. If the matching across runs is unknown, the corresponding guarantee on the pooled total drops to six deletions per run.

The analysis uses recorded costs. It requires neither a solver nor a trained model.

[Paper and version history](https://doi.org/10.5281/zenodo.18924835) · [Reproduction instructions](REPRODUCE.md)

## Reproduce the tables

Python 3.11.2 and its standard library suffice. From an otherwise empty working directory, run the following with the two scripts in the same directory as each other. Replace `/repo` by the path of the checkout.

```sh
python3 -B /repo/src/panel_audit.py
python3 -B /repo/src/omission_check.py
```

The scripts load eight hash-checked JSON files from the [fixed result snapshot](https://github.com/crabsatellite/learned-control-layers/tree/ae299a4692d5b0fef16a56a3ff693387b6e5a300/data/results). For offline use copy just the eight files named in `PIN` (add `.json`) from that commit into the working directory. Other copies with the same name can differ. Leave Python assertions enabled.

- Compare `panel_results.json` with [the main audit](data/results/panel_audit.json) for totals, matched tests and the majority-win bounds.
- Compare `omissions.json` with [the subset enumeration](data/results/omissions.json) for all 262,143 nonempty subsets, the rational endpoints and attaining sets.

The rows are three training runs, so a sample of 54 cost pairs is not a sample of 54 independent training runs.

## Check the mathematical steps

With elan installed, run the following in `src` using the pinned toolchain and package manifest.

```sh
lake exe cache get Mathlib.Tactic
lake env lean --trust=0 DeletionChecks.lean
```

The [eight local lemmas](src/DeletionChecks.lean) cover the ratio criterion, exchange inequality and counting identities. The constructions and the interpretation of the panel are given in the article. No claim of full formalization is made.

## Version note

The recorded cost comparison survives. The four-channel explanation, the plateau response claim and the proposed general scale reversal are not conclusions of this reanalysis. [Earlier code and documentation](https://github.com/crabsatellite/learned-control-layers/tree/dbd11126f1c258b85b36c0bc26c0a239ee6e8827) remain available.
