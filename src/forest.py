import time

import numpy as np

from tree import DecisionTreeClassifier


def _fit_one_tree(X, y, n_classes, seed, bootstrap, tree_params):
    rng = np.random.default_rng(seed)
    n = len(y)
    if bootstrap:
        idx = rng.integers(0, n, size=n)
        oob_mask = np.ones(n, dtype=bool)
        oob_mask[idx] = False
    else:
        idx = np.arange(n)
        oob_mask = np.zeros(n, dtype=bool)
    tree = DecisionTreeClassifier(random_state=rng, **tree_params)
    start = time.process_time()
    tree.fit(X[idx], y[idx], n_classes=n_classes)
    tree.cpu_time_ = time.process_time() - start
    oob_pred = np.full(n, -1, dtype=np.int16)
    if oob_mask.any():
        oob_pred[oob_mask] = tree.predict(X[oob_mask])
    return tree, oob_mask, oob_pred


def vote(preds, n_classes):
    counts = np.zeros((preds.shape[1], n_classes), dtype=np.int32)
    for p in preds:
        counts[np.arange(len(p)), p] += 1
    return counts


class RandomForestClassifier:
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features="sqrt", bootstrap=True,
                 oob_score=True, random_state=None, n_jobs=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.n_classes_ = int(y.max() + 1)
        self.n_features_ = X.shape[1]
        seeds = np.random.SeedSequence(self.random_state).spawn(self.n_estimators)
        params = dict(max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                      min_samples_leaf=self.min_samples_leaf, max_features=self.max_features)
        args = [(X, y, self.n_classes_, s, self.bootstrap, params) for s in seeds]

        start = time.perf_counter()
        if self.n_jobs in (None, 1):
            results = [_fit_one_tree(*a) for a in args]
        else:
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=self.n_jobs)(delayed(_fit_one_tree)(*a) for a in args)
        self.fit_time_ = time.perf_counter() - start

        self.estimators_ = [r[0] for r in results]
        self.cpu_time_ = float(sum(t.cpu_time_ for t in self.estimators_))
        self.oob_masks_ = np.array([r[1] for r in results])
        self.oob_preds_ = np.array([r[2] for r in results])
        self._y_train = y
        if self.bootstrap and self.oob_score:
            self.oob_score_, self.oob_coverage_ = self._oob(self.n_estimators)
        return self

    def _oob(self, k):
        preds = self.oob_preds_[:k]
        counts = np.zeros((preds.shape[1], self.n_classes_), dtype=np.int32)
        for p in preds:
            rows = np.where(p >= 0)[0]
            counts[rows, p[rows]] += 1
        covered = counts.sum(axis=1) > 0
        if not covered.any():
            return np.nan, 0.0
        acc = np.mean(np.argmax(counts[covered], axis=1) == self._y_train[covered])
        return float(acc), float(covered.mean())

    def tree_predictions(self, X):
        return np.array([t.predict(X) for t in self.estimators_])

    def predict(self, X):
        return np.argmax(vote(self.tree_predictions(X), self.n_classes_), axis=1)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))

    @property
    def oob_error_(self):
        return 1.0 - self.oob_score_

    @property
    def feature_importances_(self):
        imp = np.mean([t.feature_importances_ for t in self.estimators_], axis=0)
        return imp / imp.sum()

    def staged_scores(self, X, y, ks):
        y = np.asarray(y)
        preds = self.tree_predictions(X)
        rows = []
        for k in ks:
            test_acc = float(np.mean(np.argmax(vote(preds[:k], self.n_classes_), axis=1) == y))
            oob_acc, cov = self._oob(k) if self.bootstrap else (np.nan, 0.0)
            rows.append(dict(n_trees=k, test_acc=test_acc, test_error=1 - test_acc,
                             oob_acc=oob_acc, oob_error=1 - oob_acc, oob_coverage=cov))
        return rows
