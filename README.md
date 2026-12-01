# Random Forest from Scratch (UCI Dry Bean)

A multiclass CART decision tree and Random Forest written in NumPy. It has bootstrap sampling, a new random feature subset at every node, majority voting, and out-of-bag (OOB) evaluation. The experiments compare it with a single tree, bagging, and scikit-learn's Random Forest on the UCI Dry Bean dataset.

## Environment

- Python 3.14.2 (tested on Windows 11, 8 logical cores)
- Packages pinned in `requirements.txt` (NumPy 2.5.5, scikit-learn 1.9.1, pandas 3.1.2, matplotlib 3.11.2, joblib 1.6.0, ucimlrepo 0.0.7)
- The pinned versions are the ones used for the results. If they are not available for your Python version, any recent NumPy, pandas, matplotlib and scikit-learn should work (tested with Python 3.14). The code uses no Python-3.14-only syntax (a static check with `vermin` gives Python 3.6 as the minimum for the code itself) and no NumPy-2-only functions. The newest NumPy feature used is `np.random.default_rng` / `SeedSequence`, which needs NumPy 1.17 or newer. `DataFrame.to_markdown` also needs the `tabulate` package. This was only checked by reading the code, not by running it on older versions.
- Random seed: 42 everywhere. Experiment B also uses seeds 0, 1, 2, 3.
- The PDF export uses Microsoft Edge in headless mode, which comes with Windows. Without Edge, `report/report.html` is still written and can be printed to PDF from any browser.

scikit-learn is used only for `train_test_split`, metrics, `permutation_importance`, the baseline `RandomForestClassifier` in experiment A, and as a reference in one unit test. The tree and forest in `src/` use only NumPy (joblib is optional, for parallel training).

## Setup

```bash
cd rf_dry_bean
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

The dataset is downloaded with `ucimlrepo` (id 602) on the first run and cached in `data/dry_bean_cache.csv`. If the download fails, put `Dry_Bean_Dataset.csv` or `Dry_Bean_Dataset.xlsx` from the UCI page into `data/`.

## Commands

```bash
python -m pytest -q tests              # 11 unit tests, about 15 s
python experiments/run_all.py          # all experiments A to F, about 1.5 to 2 min on 8 cores
python report/build_report.py          # fills report/report_template.md from results/metrics.json -> report.md, report.pdf
python make_submission.py              # zips code, results, figures, report.pdf, README, requirements
```

Set the environment variable `RF_N_JOBS=1` to train serially. Results are identical, because each tree has its own seed. A serial run takes about 3.5 to 4 minutes.

## Layout

| Path | Content |
|---|---|
| `src/tree.py` | CART `DecisionTreeClassifier` (Gini, vectorized split search, per-node feature sampling, impurity importance) |
| `src/forest.py` | `RandomForestClassifier` (bootstrap, voting, OOB score, prefix evaluation, feature importance) |
| `src/sk_wrapper.py` | small wrapper so `sklearn.inspection.permutation_importance` accepts the fitted forest |
| `src/data.py` | data loading, label encoding, stratified 80/20 split |
| `tests/` | pytest checks |
| `experiments/run_all.py` | experiments A to F, writes `results/` and `figures/` |
| `results/` | CSV, Markdown and JSON outputs (`metrics.json` holds every number used in the report) |
| `figures/` | PNG figures |
| `report/` | report template, build script, `report.md`, `report.pdf` |

## Experiments

- **A**: single tree vs bagging vs our Random Forest vs scikit-learn's Random Forest (`results/A_comparison.csv/.md`)
- **B**: forest size from 1 to 50 trees, prefixes of one forest, 5 seeds (`results/B_*.csv`, `figures/B_forest_size.png`)
- **C**: max_features in {1, 4, 8, 16}, with tree strength and correlation (`results/C_max_features.csv`, `figures/C_max_features.png`)
- **D**: confusion matrix (`results/D_confusion_matrix.csv`, `figures/D_confusion_matrix.png`)
- **E**: impurity and permutation importance (`results/E_*.csv`, `figures/E_feature_importance.png`)
- **F**: empirical OOB fraction vs (1 - 1/N)^N and e^-1 (`results/F_oob_fraction_per_tree.csv`, `metrics.json`)
