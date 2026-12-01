import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from forest import RandomForestClassifier


class ForestWrapper(ClassifierMixin, BaseEstimator):
    """Exposes an already fitted from-scratch forest to sklearn.inspection."""

    def __init__(self, forest=None):
        self.forest = forest

    def fit(self, X, y):
        if self.forest is None:
            self.forest = RandomForestClassifier()
        self.forest.fit(X, y)
        self.classes_ = np.arange(self.forest.n_classes_)
        return self

    def predict(self, X):
        return self.forest.predict(X)
