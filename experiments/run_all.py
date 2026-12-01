import json
import os
import platform
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestClassifier as SkRandomForest
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from data import load_dry_bean
from forest import RandomForestClassifier
from sk_wrapper import ForestWrapper
from tree import DecisionTreeClassifier

SEED = 42
N_TREES = 50
STAGES = [1, 5, 10, 25, 50]
SEEDS = [42, 0, 1, 2, 3]
MAX_FEATURES = [1, 4, 8, 16]
N_JOBS = int(os.environ.get("RF_N_JOBS", "-1"))
COMMON = dict(max_depth=None, min_samples_split=2, min_samples_leaf=1)

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 11,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def metrics(y_true, y_pred):
    return dict(test_acc=float(accuracy_score(y_true, y_pred)),
                macro_f1=float(f1_score(y_true, y_pred, average="macro")))


def tree_diversity(tree_preds, y):
    correct = tree_preds == y
    agree, corr = [], []
    for i, j in combinations(range(len(tree_preds)), 2):
        agree.append(np.mean(tree_preds[i] == tree_preds[j]))
        corr.append(np.corrcoef(correct[i], correct[j])[0, 1])
    return dict(mean_tree_acc=float(correct.mean()),
                std_tree_acc=float(correct.mean(axis=1).std()),
                mean_pairwise_agreement=float(np.mean(agree)),
                mean_pairwise_error_corr=float(np.nanmean(corr)))


def fit_forest(X, y, max_features, seed):
    rf = RandomForestClassifier(n_estimators=N_TREES, max_features=max_features,
                                random_state=seed, n_jobs=N_JOBS, **COMMON)
    return rf.fit(X, y)


def main():
    t_start = time.perf_counter()
    X_tr, X_te, y_tr, y_te, feat_names, class_names = load_dry_bean(random_state=SEED)
    out = dict(setup=dict(
        python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
        platform=platform.platform(), cpu_count=os.cpu_count(), n_jobs=N_JOBS, seed=SEED,
        n_train=len(y_tr), n_test=len(y_te), n_features=X_tr.shape[1], n_classes=len(class_names),
        class_names=class_names, feature_names=feat_names, n_trees=N_TREES, **COMMON))
    print(f"train {X_tr.shape}, test {X_te.shape}")

    # A. comparison
    t = time.process_time()
    dt = DecisionTreeClassifier(max_features=None, random_state=SEED, **COMMON).fit(X_tr, y_tr)
    dt_time = time.process_time() - t
    forests = {mf: fit_forest(X_tr, y_tr, mf, SEED) for mf in (16, 4)}
    sk = SkRandomForest(n_estimators=N_TREES, max_features="sqrt", bootstrap=True, oob_score=True,
                        random_state=SEED, n_jobs=N_JOBS, **COMMON)
    t = time.perf_counter()
    sk.fit(X_tr, y_tr)
    sk_wall = time.perf_counter() - t
    sk_serial = SkRandomForest(**{**sk.get_params(), "n_jobs": 1})
    t = time.process_time()
    sk_serial.fit(X_tr, y_tr)
    sk_time = time.process_time() - t

    rows = [dict(model="Single Decision Tree (ours)", max_features=16, bootstrap=False, n_trees=1,
                 **metrics(y_te, dt.predict(X_te)), oob_acc=None, train_time_s=dt_time, wall_time_s=dt_time)]
    for name, mf in [("Bagging (ours)", 16), ("Random Forest (ours)", 4)]:
        rf = forests[mf]
        rows.append(dict(model=name, max_features=mf, bootstrap=True, n_trees=N_TREES,
                         **metrics(y_te, rf.predict(X_te)), oob_acc=rf.oob_score_,
                         train_time_s=rf.cpu_time_, wall_time_s=rf.fit_time_))
    rows.append(dict(model="Random Forest (sklearn)", max_features=4, bootstrap=True, n_trees=N_TREES,
                     **metrics(y_te, sk.predict(X_te)), oob_acc=float(sk.oob_score_),
                     train_time_s=sk_time, wall_time_s=sk_wall))
    comp = pd.DataFrame(rows)
    comp.to_csv(RESULTS / "A_comparison.csv", index=False)
    md = comp.copy()
    md["oob_acc"] = md["oob_acc"].map(lambda v: "n/a" if v is None or pd.isna(v) else f"{v:.4f}")
    for c in ("test_acc", "macro_f1"):
        md[c] = md[c].map("{:.4f}".format)
    for c in ("train_time_s", "wall_time_s"):
        md[c] = md[c].map("{:.2f}".format)
    (RESULTS / "A_comparison.md").write_text(md.to_markdown(index=False))
    out["A"] = dict(single_tree=dict(**rows[0], n_nodes=dt.n_nodes_, depth=dt.depth_),
                    bagging=rows[1], rf=rows[2], sklearn_rf=rows[3])
    print(comp.to_string())

    # B. forest size
    all_k = list(range(1, N_TREES + 1))
    stage_rows = []
    for s in SEEDS:
        rf = forests[4] if s == SEED else fit_forest(X_tr, y_tr, 4, s)
        for r in rf.staged_scores(X_te, y_te, all_k):
            stage_rows.append(dict(seed=s, **r))
    stages = pd.DataFrame(stage_rows)
    stages.to_csv(RESULTS / "B_forest_size_all.csv", index=False)
    agg = stages.groupby("n_trees").agg(
        test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"),
        oob_error_mean=("oob_error", "mean"), oob_error_std=("oob_error", "std"),
        test_error_mean=("test_error", "mean"), test_error_std=("test_error", "std"),
        oob_coverage_mean=("oob_coverage", "mean")).reset_index()
    agg.to_csv(RESULTS / "B_forest_size_mean_std.csv", index=False)
    s42 = stages[stages.seed == SEED].set_index("n_trees")
    out["B"] = dict(seeds=SEEDS, seed42={k: s42.loc[k].drop("seed").to_dict() for k in STAGES},
                    mean_std={k: agg.set_index("n_trees").loc[k].to_dict() for k in STAGES})
    plot_forest_size(stages, agg)

    # C. feature randomization
    for mf in MAX_FEATURES:
        if mf not in forests:
            forests[mf] = fit_forest(X_tr, y_tr, mf, SEED)
    c_rows = []
    for mf in MAX_FEATURES:
        rf = forests[mf]
        tp = rf.tree_predictions(X_te)
        c_rows.append(dict(max_features=mf, **metrics(y_te, rf.predict(X_te)), oob_acc=rf.oob_score_,
                           train_time_s=rf.cpu_time_, wall_time_s=rf.fit_time_, mean_depth=float(np.mean([t.depth_ for t in rf.estimators_])),
                           mean_nodes=float(np.mean([t.n_nodes_ for t in rf.estimators_])),
                           internal_nodes=int(sum((t.left_ >= 0).sum() for t in rf.estimators_)),
                           fallback_nodes=int(sum(t.n_fallback_ for t in rf.estimators_)),
                           **tree_diversity(tp, y_te)))
    cdf = pd.DataFrame(c_rows)
    cdf.to_csv(RESULTS / "C_max_features.csv", index=False)
    out["C"] = {int(r["max_features"]): r for r in c_rows}
    plot_max_features(cdf)

    # D. confusion matrix for the RF setting picked by OOB accuracy
    rf_candidates = [mf for mf in MAX_FEATURES if mf < 16]
    best_mf = max(rf_candidates, key=lambda mf: forests[mf].oob_score_)
    best = forests[best_mf]
    y_pred = best.predict(X_te)
    cm = confusion_matrix(y_te, y_pred)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(RESULTS / "D_confusion_matrix.csv")
    recall = cm.diagonal() / cm.sum(axis=1)
    out["D"] = dict(best_max_features=best_mf, selected_by="OOB accuracy",
                    **metrics(y_te, y_pred), oob_acc=best.oob_score_,
                    per_class_recall=dict(zip(class_names, map(float, recall))),
                    confusion_matrix=cm.tolist())
    pairs = [(class_names[i], class_names[j], int(cm[i, j]))
             for i in range(len(cm)) for j in range(len(cm)) if i != j]
    out["D"]["top_confusions"] = sorted(pairs, key=lambda p: -p[2])[:4]
    plot_confusion(cm, class_names, best_mf)

    # E. feature importance
    wrapper = ForestWrapper(best)
    wrapper.classes_ = np.arange(best.n_classes_)
    t = time.perf_counter()
    perm = permutation_importance(wrapper, X_te, y_te, scoring="accuracy", n_repeats=10,
                                  random_state=SEED, n_jobs=1)
    perm_time = time.perf_counter() - t
    imp = pd.DataFrame(dict(feature=feat_names, impurity=best.feature_importances_,
                            perm_mean=perm.importances_mean, perm_std=perm.importances_std))
    imp.to_csv(RESULTS / "E_feature_importance.csv", index=False)
    out["E"] = dict(perm_time_s=perm_time, n_repeats=10,
                    impurity_top5=imp.nlargest(5, "impurity")[["feature", "impurity"]].values.tolist(),
                    perm_top5=imp.nlargest(5, "perm_mean")[["feature", "perm_mean", "perm_std"]].values.tolist(),
                    perm_bottom3=imp.nsmallest(3, "perm_mean")[["feature", "perm_mean"]].values.tolist())
    corr = np.abs(np.corrcoef(X_tr, rowvar=False))
    np.fill_diagonal(corr, 0)
    partner = corr.argmax(axis=1)
    pd.DataFrame(corr, index=feat_names, columns=feat_names).round(4).to_csv(RESULTS / "E_feature_abs_correlation.csv")
    out["E"]["closest_partner"] = {f: [feat_names[p], float(corr[i, p])]
                                   for i, (f, p) in enumerate(zip(feat_names, partner))}
    plot_importance(imp)

    # F. OOB fraction
    N = len(y_tr)
    fr = np.concatenate([forests[mf].oob_masks_.mean(axis=1) for mf in MAX_FEATURES])
    out["F"] = dict(N=N, oob_theory_finite=float((1 - 1 / N) ** N),
                    inbag_theory_finite=float(1 - (1 - 1 / N) ** N), e_inv=float(np.exp(-1)),
                    unique_in_bootstrap_empirical=float(1 - fr.mean()),
                    empirical_mean=float(fr.mean()), empirical_std=float(fr.std()),
                    empirical_min=float(fr.min()), empirical_max=float(fr.max()), n_trees=int(len(fr)))
    pd.DataFrame(dict(oob_fraction=fr)).to_csv(RESULTS / "F_oob_fraction_per_tree.csv", index=False)

    out["total_runtime_s"] = time.perf_counter() - t_start
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    print(cdf.to_string())
    print(json.dumps(out["F"], indent=1))
    print(f"total runtime {out['total_runtime_s']:.1f}s")


def plot_forest_size(stages, agg):
    s42 = stages[stages.seed == SEED]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks(STAGES)
        ax.set_xticklabels(STAGES)
        ax.set_xlabel("Number of trees (log scale)")
    ax1.fill_between(agg.n_trees, agg.test_acc_mean - agg.test_acc_std, agg.test_acc_mean + agg.test_acc_std,
                     color=BLUE, alpha=0.18, lw=0, label="mean ± std, 5 seeds")
    ax1.plot(agg.n_trees, agg.test_acc_mean, color=BLUE, lw=2, label="mean, 5 seeds")
    ax1.plot(s42.n_trees, s42.test_acc, color=INK2, lw=1.2, ls="--", label="seed 42")
    m = s42[s42.n_trees.isin(STAGES)]
    ax1.plot(m.n_trees, m.test_acc, "o", color=INK2, ms=6)
    ax1.set_ylabel("Test accuracy")
    ax1.set_title("(a) Test accuracy vs forest size")
    ax1.legend(loc="lower right")

    for col, color, label in [("test_error", BLUE, "Test error"), ("oob_error", ORANGE, "OOB error")]:
        mean, std = agg[f"{col}_mean"], agg[f"{col}_std"]
        ax2.fill_between(agg.n_trees, mean - std, mean + std, color=color, alpha=0.18, lw=0)
        ax2.plot(agg.n_trees, mean, color=color, lw=2, label=f"{label} (mean ± std)")
        pts = agg[agg.n_trees.isin(STAGES)]
        ax2.plot(pts.n_trees, pts[f"{col}_mean"], "o", color=color, ms=7, mec="white", mew=1.5)
    ax2.set_ylabel("Error rate")
    ax2.set_title("(b) OOB error vs held-out test error")
    ax2.legend(loc="upper right")
    fig.suptitle(f"Random Forest (max_features=4), prefixes of one {N_TREES}-tree forest per seed", y=1.02)
    fig.savefig(FIGURES / "B_forest_size.png")
    plt.close(fig)


def plot_max_features(cdf):
    x = cdf.max_features
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    ax1.plot(x, cdf.test_acc, "o-", color=BLUE, lw=2, ms=8, label="Forest test accuracy")
    ax1.plot(x, cdf.oob_acc, "s--", color=ORANGE, lw=2, ms=8, label="Forest OOB accuracy")
    ax1.plot(x, cdf.mean_tree_acc, "^-", color=AQUA, lw=2, ms=8, label="Mean single-tree test accuracy")
    ax1.set_ylabel("Accuracy")
    ax1.set_title("(a) Ensemble accuracy and tree strength")
    ax1.legend(loc="center right")
    ax2.plot(x, cdf.mean_pairwise_agreement, "o-", color=BLUE, lw=2, ms=8, label="Mean pairwise agreement")
    ax2.plot(x, cdf.mean_pairwise_error_corr, "s--", color=YELLOW, lw=2, ms=8,
             label="Mean pairwise correlation of errors")
    ax2.set_ylabel("Value")
    ax2.set_title("(b) Similarity between trees (test set)")
    ax2.legend(loc="center right")
    for ax in (ax1, ax2):
        ax.set_xticks(MAX_FEATURES)
        ax.set_xlabel("max_features (candidate features per split)")
    fig.savefig(FIGURES / "C_max_features.png")
    plt.close(fig)


def plot_confusion(cm, names, mf):
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8.2, 7))
    im = ax.imshow(norm, cmap=SEQ, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(cm)):
        for j in range(len(cm)):
            color = "white" if norm[i, j] > 0.55 else INK
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}" if cm[i, j] else "0",
                    ha="center", va="center", fontsize=10, color=color)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Confusion matrix, our Random Forest (max_features={mf}, {N_TREES} trees)\ncount and row share (recall)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Share of true class")
    fig.savefig(FIGURES / "D_confusion_matrix.png")
    plt.close(fig)


def plot_importance(imp):
    order = imp.sort_values("perm_mean").feature
    imp = imp.set_index("feature").loc[order]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6.5), sharey=True)
    ax1.barh(imp.index, imp.impurity, color=BLUE, height=0.7)
    ax1.set_xlabel("Mean decrease in Gini impurity (normalized)")
    ax1.set_title("(a) Impurity-based importance")
    ax2.barh(imp.index, imp.perm_mean, xerr=imp.perm_std, color=ORANGE, height=0.7,
             error_kw=dict(ecolor=INK2, lw=1))
    ax2.set_xlabel("Drop in test accuracy when permuted")
    ax2.set_title("(b) Permutation importance (test set, 10 repeats)")
    for ax in (ax1, ax2):
        ax.grid(axis="y", visible=False)
    fig.savefig(FIGURES / "E_feature_importance.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
