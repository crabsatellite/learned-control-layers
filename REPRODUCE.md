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

[Historical experiment instructions](https://github.com/crabsatellite/learned-control-layers/tree/dbd11126f1c258b85b36c0bc26c0a239ee6e8827/REPRODUCE.md) describe a different workflow.
