import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from forest import RandomForestClassifier
from tree import DecisionTreeClassifier, gini


def toy_data(n=600, d=8, k=3, seed=0):
    from sklearn.datasets import make_classification
    return make_classification(n_samples=n, n_features=d, n_informative=5, n_redundant=1,
                               n_classes=k, random_state=seed)


def test_gini_known_values():
    assert gini([10, 0]) == 0.0
    assert gini([5, 5]) == pytest.approx(0.5)
    assert gini([1, 1, 1]) == pytest.approx(2 / 3)
    assert gini([3, 1]) == pytest.approx(1 - (0.75 ** 2 + 0.25 ** 2))


def test_pure_node_becomes_leaf():
    X = np.random.default_rng(0).normal(size=(50, 3))
    y = np.full(50, 2)
    tree = DecisionTreeClassifier().fit(X, y, n_classes=3)
    assert tree.n_nodes_ == 1
    assert np.all(tree.predict(X) == 2)
    assert tree.predict_proba(X[:1])[0].tolist() == [0.0, 0.0, 1.0]


def test_perfect_split_found():
    X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    tree = DecisionTreeClassifier().fit(X, y)
    assert tree.n_nodes_ == 3
    assert tree.threshold_[0] == pytest.approx(6.5)


def test_min_samples_leaf_respected():
    X, y = toy_data()
    tree = DecisionTreeClassifier(min_samples_leaf=20).fit(X, y)
    leaf_sizes = np.bincount(tree.apply(X))
    assert leaf_sizes[leaf_sizes > 0].min() >= 20


def test_reproducibility_same_seed():
    X, y = toy_data()
    a = RandomForestClassifier(n_estimators=10, random_state=7).fit(X, y)
    b = RandomForestClassifier(n_estimators=10, random_state=7).fit(X, y)
    c = RandomForestClassifier(n_estimators=10, random_state=8).fit(X, y)
    assert np.array_equal(a.predict(X), b.predict(X))
    assert np.array_equal(a.oob_masks_, b.oob_masks_)
    assert a.oob_score_ == b.oob_score_
    assert not np.array_equal(a.oob_masks_, c.oob_masks_)


def test_parallel_matches_serial():
    X, y = toy_data()
    a = RandomForestClassifier(n_estimators=6, random_state=3).fit(X, y)
    b = RandomForestClassifier(n_estimators=6, random_state=3, n_jobs=2).fit(X, y)
    assert np.array_equal(a.tree_predictions(X), b.tree_predictions(X))


def test_feature_subset_resampled_at_every_node():
    X, y = toy_data(d=8)
    tree = DecisionTreeClassifier(max_features=1, random_state=0).fit(X, y)
    used = set(tree.feature_[tree.feature_ >= 0])
    # with one feature per tree (and no fallback) every split would use the same feature
    assert tree.n_fallback_ == 0
    assert len(used) > 4


def test_fallback_to_untried_features():
    rng = np.random.default_rng(0)
    X = np.column_stack([np.zeros(40), rng.normal(size=40)])
    y = (X[:, 1] > 0).astype(int)
    for seed in range(10):
        tree = DecisionTreeClassifier(max_features=1, random_state=seed).fit(X, y)
        assert tree.feature_[0] == 1
    assert any(DecisionTreeClassifier(max_features=1, random_state=s).fit(X, y).n_fallback_ > 0
               for s in range(10))


def test_oob_fraction_close_to_e_inverse():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(5000, 2))
    y = (X[:, 0] > 0).astype(int)
    rf = RandomForestClassifier(n_estimators=30, max_depth=2, random_state=0).fit(X, y)
    frac = rf.oob_masks_.mean()
    assert frac == pytest.approx(np.exp(-1), abs=0.01)
    assert rf.oob_coverage_ == pytest.approx(1.0, abs=1e-3)


def test_tree_accuracy_close_to_sklearn():
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier as SkTree
    X, y = toy_data(n=1500)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    ours = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr).score(Xte, yte)
    ref = SkTree(random_state=0).fit(Xtr, ytr).score(Xte, yte)
    assert abs(ours - ref) < 0.03
    ours_d3 = DecisionTreeClassifier(max_depth=3).fit(Xtr, ytr).score(Xte, yte)
    ref_d3 = SkTree(max_depth=3, random_state=0).fit(Xtr, ytr).score(Xte, yte)
    assert ours_d3 == pytest.approx(ref_d3, abs=0.01)


def test_staged_scores_last_prefix_matches_full_forest():
    X, y = toy_data()
    rf = RandomForestClassifier(n_estimators=10, random_state=0).fit(X[:400], y[:400])
    rows = rf.staged_scores(X[400:], y[400:], ks=[1, 5, 10])
    assert rows[-1]["test_acc"] == pytest.approx(rf.score(X[400:], y[400:]))
    assert rows[-1]["oob_acc"] == pytest.approx(rf.oob_score_)
    assert rows[0]["oob_coverage"] < 0.5
