# EXPLAIN_ME (for you, not for submission)

A walkthrough of `src/tree.py` and `src/forest.py`. For each step, the key line is quoted so you can find it and explain it.

---

## tree.py

### `gini(counts)`
Gini impurity of a node from its class counts: `1 - sum(p_k^2)`. It is 0 for a pure node and largest when the classes are balanced (0.5 for 2 classes).
```python
p = counts / n
return 1.0 - np.sum(p ** 2)
```

### `number_of_features_to_try(max_features, d)`
Turns `None`, `"sqrt"` or an int into m, the number of candidate features per node. For Dry Bean, `"sqrt"` gives `int(sqrt(16)) = 4` and `None` gives 16.

### `DecisionTreeClassifier.fit(X, y, n_classes=None)`
- `n_classes` is passed in by the forest. A bootstrap sample can miss a rare class, but every tree must still output probability vectors of the same length.
- The tree is not stored as Node objects. It is five lists that become arrays at the end: `feature_`, `threshold_`, `left_`, `right_`, `value_` (class proportions). Node number i is position i in every list, and a leaf has `left_ == -1`.
- `fit` sets things up and calls `self._grow(X, y, depth=0)` once for the root. Everything else happens in `_grow`.
- At the end, the importances are normalized to sum to 1.

### `_grow(X, y, depth)`: building the tree recursively
1. Create a node for these samples, initially as a leaf, storing its class proportions.
```python
counts = np.bincount(y, minlength=self.n_classes_)
self.value_.append(counts / len(y))
```
2. Stopping rules: if any of them holds, the node stays a leaf.
```python
too_deep = self.max_depth is not None and depth >= self.max_depth
too_small = len(y) < self.min_samples_split or len(y) < 2 * self.min_samples_leaf
if parent_gini == 0 or too_deep or too_small:
    return node
```
3. Look for the best split. If there is none (`None`), the node also stays a leaf.
4. Otherwise, add to the feature importance, split the samples, and call `_grow` on each half. The return value is the child's node number.
```python
self._importance[feature] += len(y) / self._n_train * gain
go_left = X[:, feature] <= threshold
self.left_[node] = self._grow(X[go_left], y[go_left], depth + 1)
self.right_[node] = self._grow(X[~go_left], y[~go_left], depth + 1)
```
The tree is about 30 levels deep, so recursion is no problem.

### `_best_split(X, y, parent_gini)`: per-node feature sampling
This is the per-node random feature selection. `_grow` calls it for every node, so a new random subset is drawn each time.
```python
features = self._rng.permutation(self.n_features_)        # new random order at THIS node
best = self._search(X, y, features[:self.m_], parent_gini)  # try the first m
```
Fallback (your requested change): if those m give no valid split, try the remaining features one by one, in the same random order, and stop at the first one that works. Only if all d fail does the node become a leaf.
```python
for f in features[self.m_:]:
    best = self._search(X, y, [f], parent_gini)
    if best is not None:
        break
```
Note for questions: scikit-learn's rule is slightly different. It keeps drawing only while the drawn features are *constant* in the node, and it stops once it has m non-constant ones, even if none of them improves Gini. Ours also continues when the features are non-constant but give no improvement (or none that respects `min_samples_leaf`). On Dry Bean it almost never triggers. `n_fallback_` counts it per tree: 3 times out of about 44,000 split nodes in the max_features = 1 forest, and 0 times for max_features = 4 and 8 (see `results/C_max_features.csv`, column `fallback_nodes`). The features are continuous and the nodes being split are impure, so almost any feature offers some cut that lowers Gini. The unit test `test_fallback_to_untried_features` builds a case where it does trigger (one constant feature).

### `_search(X, y, features, parent_gini)`: the vectorized best split search
This is the most important function to understand. Shapes: n samples in the node, m candidate features, K classes.
1. Sort each candidate feature column. `order[:, j]` is the sample order for feature j, and `sorted_values` holds the sorted values.
```python
order = np.argsort(values, axis=0, kind="stable")
sorted_values = np.sort(values, axis=0)
```
2. One-hot encode the labels in sorted order and take a cumulative sum. `left[i, j, k]` is the number of class-k samples among the first i+1 samples sorted by feature j, which is the left child's class counts if we cut after position i. The right child's counts are the node totals minus that.
```python
one_hot = np.eye(self.n_classes_)[y[order]]          # (n, m, K)
left = np.cumsum(one_hot, axis=0)[:-1]                 # (n-1, m, K)
right = np.bincount(y, minlength=self.n_classes_) - left
```
3. The weighted Gini of a cut, `(n_L * G_L + n_R * G_R) / n`, simplifies to `1 - (sum_k L_k^2 / n_L + sum_k R_k^2 / n_R) / n`. So the best cut is the one with the largest `score = sum L^2 / n_L + sum R^2 / n_R`, and it is computed for every cut of every feature at once.
```python
score = np.sum(left ** 2, axis=2) / n_left + np.sum(right ** 2, axis=2) / n_right
```
   (Derivation in one line: `n_L * G_L = n_L - sum L_k^2 / n_L`, and the same for the right side, and `n_L + n_R = n`.)
4. Mask invalid cuts. You can't cut between two equal values, and each child needs at least `min_samples_leaf` samples.
```python
valid = sorted_values[1:] > sorted_values[:-1]
valid[:msl - 1] = False
valid[n - msl:] = False
```
5. Take the best (cut, feature) with one `argmax`, turn the score back into a Gini decrease, and reject it if the decrease is not positive. The threshold is the midpoint between the two neighbouring sorted values. The `if threshold >= high` line guards a rare floating-point case where the midpoint of two very close numbers rounds up to `high`.
```python
i, j = np.unravel_index(np.argmax(score), score.shape)
gain = parent_gini - (1.0 - score[i, j] / n)
threshold = (low + high) / 2
```
Cost: one sort per feature per node, and the rest is array arithmetic with no Python loop over thresholds.

### `apply(X)`, `predict_proba(X)`, `predict(X)`, `score(X, y)`
`apply` moves all samples down the tree together, one level per loop. Samples that already sit in a leaf stay where they are. After `depth_` steps, everyone is in a leaf.
```python
go_left = X[rows, self.feature_[node]] <= self.threshold_[node]
child = np.where(go_left, self.left_[node], self.right_[node])
node = np.where(self.left_[node] == -1, node, child)
```
`predict_proba` looks up the leaf proportions, and `predict` takes the argmax (the majority class).

---

## forest.py

### `_fit_one_tree(X, y, n_classes, seed, bootstrap, tree_params)`
Trains one tree. It is a top-level function so joblib can send it to worker processes.
- **Bootstrap:** draw N indices with replacement, and mark everything not drawn as OOB.
```python
idx = rng.integers(0, n, size=n)
oob_mask = np.ones(n, dtype=bool); oob_mask[idx] = False
```
- The same `rng` is passed to the tree (`random_state=rng`), so one seed controls both the bootstrap and the per-node feature draws of that tree.
- The tree immediately predicts its own OOB samples, and those predictions are stored (`-1` for in-bag samples). This is what makes OOB at any prefix cheap later.

### `vote(preds, n_classes)`
Turns a (T, n) matrix of tree predictions into (n, K) vote counts. `argmax` over K then gives the majority vote. Ties go to the lowest class index.

### `RandomForestClassifier.fit(X, y)`
- **Independent seeds per tree:**
```python
seeds = np.random.SeedSequence(self.random_state).spawn(self.n_estimators)
```
  `spawn` creates child seeds that are statistically independent, and tree t always gets child t. So the results do not depend on `n_jobs` or on the order in which workers finish (there is a test for this).
- Serial or joblib-parallel training. `fit_time_` is the wall-clock time of this part, and `cpu_time_` is the sum of the per-tree CPU times (`time.process_time()` inside each worker), which is what the report uses because it does not depend on machine load.
- Stores `estimators_`, `oob_masks_` (T × N bool), and `oob_preds_` (T × N), then computes `oob_score_` and `oob_coverage_`.

### `_oob(k)`: OOB voting
For each of the first k trees, add a vote **only for the samples where that tree was OOB**:
```python
rows = np.where(p >= 0)[0]                    # samples OOB for this tree
counts[rows, p[rows]] += 1
covered = counts.sum(axis=1) > 0              # got at least one OOB vote
acc = mean(argmax(counts[covered]) == y[covered])
```
Samples with no OOB vote (common when k is small) are left out, and the share that got a vote is returned as coverage.

### `predict`, `score`, `tree_predictions`
`tree_predictions` returns the (T, n) matrix. Experiment C also uses it to measure tree strength and the agreement/correlation between trees.

### `feature_importances_`
The mean of the trees' normalized impurity importances, renormalized to sum to 1.

### `staged_scores(X, y, ks)`
Prefix evaluation. It predicts once with all trees, then for each k votes with `preds[:k]` and calls `_oob(k)`. So 50 trees are trained once and evaluated at 1, 5, 10, 25 and 50 trees, and for the plot at every k.

### Bagging
Bagging is just `RandomForestClassifier(max_features=None)` (or 16). Bootstrap stays on, and every node considers all features.

---

## 10 likely professor questions

1. **Where exactly is the feature subset re-sampled, and how do you know it is per node and not per tree?**
   In `_best_split`: `features = self._rng.permutation(self.n_features_)` runs once for each node being split, because `_grow` calls `_best_split` for every node. The test `test_feature_subset_resampled_at_every_node` grows a tree with max_features = 1 and checks that the fallback was never used and that the splits still use more than 4 different features. With one fixed feature per tree, every split would have to use that same feature.

2. **How do you find the best threshold without looping over all thresholds?**
   Sort the feature, take the cumulative class counts in sorted order, and you get the left/right counts for every cut at once. Then the Gini of every cut is a vectorized formula, and `argmax` picks the best. Invalid cuts (equal neighbouring values, or too few samples in a leaf) are masked with `-inf`.

3. **Why are thresholds midpoints?**
   Any threshold between two neighbouring distinct values gives the same split of the training data. The midpoint is the natural choice for unseen values in between, and it is also what scikit-learn does.

4. **What happens if none of the m sampled features can split the node?**
   We keep trying the remaining features in random order, and the node only becomes a leaf when all of them fail. This is close to scikit-learn's behaviour, which redraws when features are constant. Without it, a node could stop early only because of an unlucky draw, especially with `max_features=1`.

5. **How do you guarantee reproducibility, also with parallel training?**
   `SeedSequence(seed).spawn(T)` gives one independent child seed per tree, and that seed drives both the bootstrap and the feature sampling. Tree t always uses child t, so serial and parallel runs give identical trees. This is tested in `test_parallel_matches_serial`.

6. **How is the OOB prediction for a sample computed?**
   Only trees whose bootstrap did not include that sample vote for it. We store each tree's predictions on its own OOB samples (`oob_preds_`, `-1` elsewhere), sum votes per sample, and take the majority. Samples with no OOB tree are excluded and reported as coverage.

7. **Why is OOB error higher than test error for small forests but about equal at 50 trees?**
   Each sample's OOB vote comes from only about 37% of the trees, so a 10-tree forest's OOB estimate behaves like a forest of about 4 trees, which is worse. At 50 trees each sample gets about 18 OOB votes, that ensemble is already on the plateau, and OOB matches test within the test-set noise (gap 0.28 points vs a standard error of about 0.52).

8. **Why 36.8%?**
   P(not drawn in one draw) = 1 - 1/N. Over N independent draws this is (1 - 1/N)^N, which tends to e^-1 because N·ln(1 - 1/N) tends to -1. For N = 10888 it is 0.36786, and we measured 0.3680 on average over 200 trees.

9. **Why did Random Forest barely beat bagging here, and why does max_features=1 still do well?**
   The Dry Bean features are highly redundant (Area vs ConvexArea r = 0.9999, Compactness vs ShapeFactor3 r = 0.999). So even a random single feature is often a near copy of a good one. And bagged trees already differ because there are several equivalent features to choose from. Our measurements show the trade-off: from max_features 1 to 16, tree accuracy goes up (0.870 to 0.889) and so does error correlation (0.42 to 0.52). The two effects nearly cancel, so the forest accuracy curve is flat (0.917 to 0.920).

10. **Why does permutation importance disagree with impurity importance?**
    Impurity importance is measured on training splits. It splits credit among correlated features and favours features with many split points. Permutation importance measures the test accuracy lost when one feature is scrambled, but if a near-duplicate exists the model just uses the twin, so the loss is small. That is why Area, ConvexArea and EquivDiameter are near zero by permutation, while Roundness and ShapeFactor4, which have no close twin, rank high.

### Bonus quick facts
- Why is our forest slower than scikit-learn's? scikit-learn's splitter is compiled Cython that works on pre-sorted index arrays. Ours re-sorts at every node in NumPy and has Python overhead per node. It is still fast enough: about 0.5 s per tree with m = 4.
- Why does the 1→2 tree step look flat in plot B? With 2 trees, every disagreement is a tie (broken to the lowest class index), so 2 trees are not better than 1.
- Why are bagged trees smaller than the single tree (950 vs 1375 nodes)? A bootstrap sample has only about 63% distinct points, so there is less to memorize.
- Why did you pick max_features = 8 for the confusion matrix? It had the best OOB accuracy, and selecting by OOB avoids using the test set for model choice.
