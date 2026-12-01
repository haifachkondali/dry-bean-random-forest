import numpy as np


def gini(counts):
    counts = np.asarray(counts, dtype=float)
    n = counts.sum()
    if n == 0:
        return 0.0
    p = counts / n
    return 1.0 - np.sum(p ** 2)


def number_of_features_to_try(max_features, n_features):
    if max_features is None:
        return n_features
    if max_features == "sqrt":
        return int(np.sqrt(n_features))
    return min(int(max_features), n_features)


class DecisionTreeClassifier:
    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y, n_classes=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.n_classes_ = n_classes if n_classes is not None else int(y.max()) + 1
        self.n_features_ = X.shape[1]
        self.m_ = number_of_features_to_try(self.max_features, self.n_features_)
        self._rng = np.random.default_rng(self.random_state)
        self._n_train = len(y)
        self._importance = np.zeros(self.n_features_)
        self.n_fallback_ = 0
        self.depth_ = 0

        self.feature_, self.threshold_, self.left_, self.right_, self.value_ = [], [], [], [], []
        self._grow(X, y, depth=0)

        self.feature_ = np.array(self.feature_)
        self.threshold_ = np.array(self.threshold_)
        self.left_ = np.array(self.left_)
        self.right_ = np.array(self.right_)
        self.value_ = np.array(self.value_)
        self.n_nodes_ = len(self.feature_)
        total = self._importance.sum()
        self.feature_importances_ = self._importance / total if total > 0 else self._importance
        return self

    def _grow(self, X, y, depth):
        counts = np.bincount(y, minlength=self.n_classes_)
        node = len(self.feature_)
        self.feature_.append(-1)
        self.threshold_.append(0.0)
        self.left_.append(-1)
        self.right_.append(-1)
        self.value_.append(counts / len(y))
        self.depth_ = max(self.depth_, depth)

        parent_gini = gini(counts)
        too_deep = self.max_depth is not None and depth >= self.max_depth
        too_small = len(y) < self.min_samples_split or len(y) < 2 * self.min_samples_leaf
        if parent_gini == 0 or too_deep or too_small:
            return node

        split = self._best_split(X, y, parent_gini)
        if split is None:
            return node

        feature, threshold, gain = split
        self._importance[feature] += len(y) / self._n_train * gain
        go_left = X[:, feature] <= threshold
        self.feature_[node] = feature
        self.threshold_[node] = threshold
        self.left_[node] = self._grow(X[go_left], y[go_left], depth + 1)
        self.right_[node] = self._grow(X[~go_left], y[~go_left], depth + 1)
        return node

    def _best_split(self, X, y, parent_gini):
        features = self._rng.permutation(self.n_features_)
        best = self._search(X, y, features[:self.m_], parent_gini)
        if best is None and self.m_ < self.n_features_:
            self.n_fallback_ += 1
            for f in features[self.m_:]:
                best = self._search(X, y, [f], parent_gini)
                if best is not None:
                    break
        return best

    def _search(self, X, y, features, parent_gini):
        n = len(y)
        msl = self.min_samples_leaf
        values = X[:, features]
        order = np.argsort(values, axis=0, kind="stable")
        sorted_values = np.sort(values, axis=0)

        one_hot = np.eye(self.n_classes_)[y[order]]
        left = np.cumsum(one_hot, axis=0)[:-1]
        right = np.bincount(y, minlength=self.n_classes_) - left
        n_left = np.arange(1, n)[:, None]
        n_right = n - n_left

        # weighted Gini of a cut = 1 - score / n
        score = np.sum(left ** 2, axis=2) / n_left + np.sum(right ** 2, axis=2) / n_right

        valid = sorted_values[1:] > sorted_values[:-1]
        valid[:msl - 1] = False
        valid[n - msl:] = False
        if not valid.any():
            return None
        score[~valid] = -np.inf

        i, j = np.unravel_index(np.argmax(score), score.shape)
        gain = parent_gini - (1.0 - score[i, j] / n)
        if gain <= 1e-12:
            return None
        low, high = sorted_values[i, j], sorted_values[i + 1, j]
        threshold = (low + high) / 2
        if threshold >= high:
            threshold = low
        return int(features[j]), float(threshold), float(gain)

    def apply(self, X):
        X = np.asarray(X, dtype=float)
        rows = np.arange(len(X))
        node = np.zeros(len(X), dtype=int)
        for _ in range(self.depth_):
            go_left = X[rows, self.feature_[node]] <= self.threshold_[node]
            child = np.where(go_left, self.left_[node], self.right_[node])
            node = np.where(self.left_[node] == -1, node, child)
        return node

    def predict_proba(self, X):
        return self.value_[self.apply(X)]

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
