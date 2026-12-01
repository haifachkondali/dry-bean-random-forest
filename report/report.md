# Random Forest from Scratch on the Dry Bean Dataset

<div class="titleblock"><b>Author:</b> Haifa Chkoundali<br><b>Student ID:</b> LJ2602207<br><b>Course:</b> Artificial Intelligence, Beihang University<br><b>Date:</b> December 2026</div>

## 1. Setup

| Item | Value |
|---|---|
| Environment | Python 3.14.2, NumPy 2.5.5, scikit-learn 1.9.1 (full list in `requirements.txt`) |
| Machine | Windows-11-10.0.26300-SP0, 8 logical cores |
| Data | UCI Dry Bean, 13611 samples, 16 numeric features, 7 classes, no normalization |
| Split | stratified 80/20 with `random_state=42`: 10888 train, 2723 test |
| Seed | 42 for everything (extra seeds 0, 1, 2, 3 only in experiment B) |
| Tree settings (all models) | `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, Gini |
| Ensembles | 50 trees, bootstrap samples of size N, majority vote |
| Single tree baseline | `max_features=None` (all 16 features at every split), no bootstrap, trained on the full training set |
| Bagging | my forest with `max_features=16` (all features), bootstrap on |
| Random Forest | my forest with `max_features="sqrt"`, which is 4 here |
| Training time | total CPU time spent building the trees (`time.process_time()` inside each worker, summed over trees). Forests were trained in parallel with joblib (`n_jobs=-1`); the wall-clock times are also saved in the CSV files. On Windows, `time.process_time()` has a resolution of about 15.6 ms, so the single-tree time (1.70 s) is only precise to a few hundredths of a second |

The whole pipeline (`experiments/run_all.py`) ran in 170 seconds. I report CPU time instead of wall-clock time because the wall-clock times of the parallel runs changed a lot from one run to the next (other programs, CPU boost), even though the accuracies were identical every time. CPU time doesn't depend on how many cores happened to be free. I timed the scikit-learn baseline the same way, with an extra `n_jobs=1` fit that gives the same model.

## 2. Implementation summary

### Decision tree (`src/tree.py`)

The tree is a CART classifier with Gini impurity. I store it as flat NumPy arrays (feature, threshold, left child, right child, class proportions), so prediction is a vectorized walk down the tree. To find the best split at a node, each candidate feature is sorted once, and a cumulative sum of one-hot labels gives the class counts on the left side of every possible cut. The right side is the node total minus the left side. With these counts I get the weighted Gini of every threshold of every candidate feature in one array operation, and the split with the largest impurity decrease wins. Thresholds are midpoints between neighbouring distinct values. A node becomes a leaf if it is pure, if it reached `max_depth`, if it has fewer than `min_samples_split` samples, if no cut respects `min_samples_leaf`, or if no split decreases impurity. A leaf stores the class proportions and predicts the majority class. Impurity-based feature importance adds `n_node / N * impurity decrease` to the feature used at each split and is normalized at the end.

### Per-node feature sampling

At every node the tree draws a new random permutation of the 16 features and evaluates the first m of them. If none of those m features gives a valid improving split (for example because they are constant in that node), it goes through the remaining untried features one by one and takes the first one that works. The node only becomes a leaf when all 16 features fail. scikit-learn does something similar when the sampled features are constant, and it keeps a branch from stopping early because of an unlucky draw. A unit test checks that the sampled subsets change from node to node. On Dry Bean the fallback almost never triggered: over all 99290 split nodes of the max_features = 1, 4 and 8 forests, it was used 3 times (all with max_features = 1). With 16 continuous features and `min_samples_leaf=1`, a randomly chosen feature almost always offers some cut that lowers the Gini impurity, so this choice has practically no effect on the results below.

### Bootstrap and seeds (`src/forest.py`)

`np.random.SeedSequence(seed).spawn(n_estimators)` gives each tree its own independent child seed. The tree uses that generator to draw N indices with replacement (`rng.integers(0, N, N)`) and then for its per-node feature sampling. Since every tree owns its seed, the results are the same with or without parallel training.

### OOB evaluation

For every tree, a boolean mask marks the training samples that were not drawn, and I store the tree's predictions for exactly those samples. The OOB prediction of sample i is the majority vote of only the trees for which i was out of bag. OOB accuracy is computed over the samples that got at least one OOB vote, and I also report that fraction (coverage). Because the per-tree OOB predictions are kept, I can get the OOB and test scores of the first k trees without retraining.

### Tests (`tests/`)

There are 11 pytest checks: Gini values, pure node to leaf, a perfect split at the right midpoint, `min_samples_leaf`, same seed gives identical forests, parallel equals serial, per-node resampling, the fallback to untried features, OOB fraction close to e^-1, accuracy close to scikit-learn's tree (and equal within 0.01 at depth 3), and prefix scores matching the full forest.

## 3. Results

### A. Model comparison

| Model | max_features | Bootstrap | Trees | Test acc | Macro-F1 | OOB acc | Train CPU time (s) |
|---|---|---|---|---|---|---|---|
| Single Decision Tree (ours) | 16 | no | 1 | 0.8957 | 0.9122 | n/a | 1.70 |
| Bagging (ours) | 16 | yes | 50 | 0.9174 | 0.9300 | 0.9227 | 95.33 |
| Random Forest (ours) | 4 | yes | 50 | 0.9199 | 0.9331 | 0.9228 | 29.31 |
| Random Forest (scikit-learn) | 4 | yes | 50 | 0.9214 | 0.9335 | 0.9229 | 4.05 |

Bagging improves test accuracy over the single tree by 2.17 percentage points. Random feature selection adds another 0.26 points on top of bagging. My forest is within 0.15 points of scikit-learn's forest with the same settings, and the OOB accuracies agree to the third decimal. For scale, the standard error of a test accuracy around 92% on 2723 samples is about 0.52 points, so only the gap between the single tree and the ensembles is clearly bigger than test-set noise. My forest trains about 7 times slower than scikit-learn's compiled Cython version, which I expected for plain NumPy code.

### B. Effect of forest size

![Forest size](../figures/B_forest_size.png)

Seed 42, prefixes of one 50-tree Random Forest:

| Trees | Test acc | Test error | OOB error | OOB coverage |
|---|---|---|---|---|
| 1 | 0.8865 | 0.1135 | 0.1098 | 0.368 |
| 5 | 0.9071 | 0.0929 | 0.1015 | 0.903 |
| 10 | 0.9148 | 0.0852 | 0.0943 | 0.989 |
| 25 | 0.9196 | 0.0804 | 0.0828 | 1.000 |
| 50 | 0.9199 | 0.0801 | 0.0772 | 1.000 |

Mean ± standard deviation over 5 seeds (42, 0, 1, 2, 3):

| Trees | Test acc | Test error | OOB error |
|---|---|---|---|
| 1 | 0.8838 ± 0.0033 | 0.1162 | 0.1145 ± 0.0043 |
| 5 | 0.9084 ± 0.0011 | 0.0916 | 0.1048 ± 0.0025 |
| 10 | 0.9149 ± 0.0007 | 0.0851 | 0.0948 ± 0.0010 |
| 25 | 0.9185 ± 0.0018 | 0.0815 | 0.0818 ± 0.0019 |
| 50 | 0.9192 ± 0.0009 | 0.0808 | 0.0772 ± 0.0007 |

The plot shows every prefix from 1 to 50 trees, and the dots mark the five sizes in the tables. The flat step between 1 and 2 trees comes from voting: with two trees, every disagreement is a tie, so two trees aren't really better than one. When the vote is tied, `argmax` picks the class with the lowest index, so with 2 trees every disagreement goes to the lower-index class. From 3 trees on, accuracy climbs quickly and then levels off.

### C. Feature randomization

![max_features](../figures/C_max_features.png)

| max_features | Test acc | Macro-F1 | OOB acc | Train CPU time (s) | Mean single-tree acc | Pairwise agreement | Error correlation | Mean nodes per tree |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.9177 | 0.9303 | 0.9181 | 21.59 | 0.8699 | 0.8581 | 0.423 | 1769 |
| 4 (sqrt) | 0.9199 | 0.9331 | 0.9228 | 29.31 | 0.8839 | 0.8837 | 0.482 | 1171 |
| 8 | 0.9203 | 0.9328 | 0.9236 | 49.72 | 0.8872 | 0.8899 | 0.499 | 1034 |
| 16 (bagging) | 0.9174 | 0.9300 | 0.9227 | 95.33 | 0.8894 | 0.8957 | 0.520 | 950 |

"Mean single-tree acc" is the average test accuracy of the 50 individual trees (their strength). "Pairwise agreement" is the share of test samples on which two trees predict the same class, averaged over all 1225 pairs. "Error correlation" is the correlation between two trees' correct/wrong indicators on the test set, also averaged over pairs.

### D. Confusion matrix

![Confusion matrix](../figures/D_confusion_matrix.png)

The forest shown is the one with the highest OOB accuracy among the Random Forest settings (max_features = 8, OOB accuracy 0.9236). I picked it by OOB accuracy so that the test set isn't used for model selection. Its test accuracy is 0.9203 and its macro-F1 is 0.9328. BOMBAY is recognized perfectly (recall 100%), which makes sense because these beans are much bigger than the others: their mean area in the data is more than twice that of any other class. The weakest class is SIRA (recall 84.8%). The biggest confusions are SIRA predicted as DERMASON (59 samples) and DERMASON predicted as SIRA (43), followed by BARBUNYA predicted as CALI (16). Most of the errors are between varieties that have a similar size and shape.

### E. Feature importance

![Feature importance](../figures/E_feature_importance.png)

Both methods put Perimeter first (impurity 0.154, permutation drop 11.6 accuracy points). After that they disagree. By impurity, the next features are ShapeFactor1, ShapeFactor3 and Compactness. By permutation, they are Roundness (8.1 points) and ShapeFactor4 (4.9 points). This happens because many Dry Bean features are near copies of each other. Area and ConvexArea have |r| = 0.9999, Compactness and ShapeFactor3 have 0.9987, and Perimeter and EquivDiameter have 0.991. When one of them is permuted, the trees can still use its twin, so its permutation importance drops close to zero, while impurity importance spreads the credit across the whole group. Roundness and ShapeFactor4 have no close twin (highest |r| 0.78 and 0.71), so shuffling them costs real accuracy. My reading is that the model relies on overall size (Perimeter or one of its copies), elongation (the Compactness/ShapeFactor3/AspectRatio group), Roundness and ShapeFactor4. The exact ranking inside a group of correlated features doesn't mean much.

### F. Out-of-bag fraction

With N = 10888, the chance that a given sample is never drawn is (1 - 1/N)^N = 0.36786, very close to e^-1 = 0.36788. Over all 200 trees grown in experiment C, the measured OOB fraction per tree was 0.36800 on average (std 0.00319, range 0.3607 to 0.3747). Equivalently, a bootstrap sample contains about 63.2% distinct training points (theory: 1 - (1 - 1/N)^N = 63.2%).

## 4. Discussion

### Why a single tree has high variance

A fully grown tree keeps splitting until every leaf is pure. My single tree has 1375 nodes and depth 29 and fits the training set perfectly, so it also fits its noise. Each split depends on which threshold won, often by a small margin, and a change near the top gets copied down the whole subtree. I can see this in the bagging trees: two of them, trained on two bootstrap samples of the same data, agree on only 89.6% of the test set, while each one is about 88.9% accurate. A small change in the training data changes the prediction for about one test bean in ten, and that is the high variance.

### Why bootstrap sampling creates useful diversity

Each bootstrap sample leaves out about 37% of the points and repeats others, so every tree sees a slightly different dataset and makes different mistakes. The vote keeps what the trees agree on and cancels part of the errors that belong to only one tree. This was the biggest gain in experiment A: from 0.8957 for one tree to 0.9174 for bagging. Each bagged tree is a bit weaker than the full tree (mean 0.8894 vs 0.8957), because it only sees about 63% of the distinct points, but the vote more than makes up for it.

### Why Random Forest also randomizes the features at each split

With bagging alone, the trees stay quite similar, because the strongest features win the top splits in almost every bootstrap sample. In my results the bagged trees have an error correlation of 0.520, and voting helps less when the trees make the same mistakes. Drawing a new random subset of features at every node forces some trees to split on other features, so they take different paths and their errors overlap less. With max_features = 4 the error correlation drops to 0.482, and with max_features = 1 to 0.423. It also makes training faster: 29.3 s of CPU time instead of 95.3 s for bagging, since each node evaluates 4 features instead of 16.

### Bagging vs Random Forest

Both train many trees on bootstrap samples and let them vote. Bagging lets every split look at all features, so its only source of diversity is the resampling of the data. Random Forest adds a second source: each split may only use a random subset of the features. Bagging is the special case of Random Forest with max_features = d, and in my code max_features = 16 gives exactly the bagging model. On this dataset the extra gain of Random Forest over bagging was small (0.9174 to 0.9199 test, 0.9227 to 0.9228 OOB), smaller than the test-set noise. I think this is because the features are so redundant: even without feature sampling there are several equally good copies of each feature, so the trees already differ somewhat.

### Why about 36.8% of samples are OOB

In one draw, a given sample is picked with probability 1/N and missed with probability 1 - 1/N. The N draws are independent, so it is missed every time with probability (1 - 1/N)^N. Taking the log gives N ln(1 - 1/N). Since ln(1 - x) is about -x for small x, this tends to N * (-1/N) = -1 as N grows, so (1 - 1/N)^N tends to e^-1 ≈ 0.368. For N = 10888 the exact value is 0.36786, and the measured average over 200 trees was 0.36800.

### Is OOB a good estimate of test performance here?

Yes, once the forest has enough trees. With 50 trees (seed 42), the OOB error is 0.0772 and the test error is 0.0801, a gap of 0.28 points. That is below the test-set standard error of about 0.52 points, and the same small gap shows up in the 5-seed mean (0.0772 vs 0.0808). The OOB accuracies of my forest and scikit-learn's are also almost identical. For small forests, OOB is pessimistic. Each OOB prediction only uses the trees that didn't see that sample, about 37% of them, so the OOB error of a 10-tree forest behaves like the error of a forest of about 4 trees. In plot B(b), the orange curve lags behind the blue one: at 10 trees the OOB error is 0.0948 vs a test error of 0.0851. Also, with very few trees many samples get no OOB vote at all (coverage 36.8% with 1 tree and 90.3% with 5), and the two curves meet at around 20 to 25 trees. OOB gave me a usable estimate without touching the test set, which is why I used it to choose the forest in part D.

### How the number of trees affects accuracy and stability

Mean test accuracy goes from 0.8838 with 1 tree to 0.9149 with 10, 0.9185 with 25 and 0.9192 with 50. Most of the gain happens in the first 10 to 25 trees, and after that the curve is almost flat. Adding trees did not cause overfitting; the error just levels off. The forest also becomes more stable: the standard deviation of test accuracy across the 5 seeds falls from 0.33 points with 1 tree to 0.09 points with 50, so with 50 trees the result hardly depends on the seed. More trees can't remove the part of the error that comes from the trees being correlated, and that part is what remains at the plateau.

### How max_features changes strength and correlation

When max_features goes from 1 to 16, individual trees get stronger (mean single-tree accuracy 0.8699 to 0.8894) but also more alike (agreement 0.858 to 0.896, error correlation 0.423 to 0.520). With max_features = 1 the trees are the most diverse but also the weakest, because many splits are made on a poor feature, and the trees grow bigger (1769 nodes on average vs 950). With 16, the trees are strong but correlated, so the vote helps less. Test accuracy of the forest is highest in the middle, at 4 and 8 (0.9199 and 0.9203), and lower at both ends (0.9177 for 1 and 0.9174 for 16). OOB accuracy tells almost the same story, except that 16 (0.9227) is about as good as 4 (0.9228) and only max_features = 1 is clearly worse (0.9181). This matches Breiman's idea that forest error depends on both tree strength and tree correlation. Still, the differences between settings are only around 0.3 points and the curve is quite flat, so on this dataset the forest isn't very sensitive to max_features. The default sqrt(d) = 4 works well and is cheaper to train than 8 or 16.

## 5. Acknowledgment of AI assistance

I used an AI coding assistant (Claude, by Anthropic) to help write the code, the experiment script and this report, including the vectorized split search and the plotting code. I went through all of the code, ran the tests and the experiments, and checked that the numbers in the report come from the result files. I understand how the implementation works and why the results look the way they do.

## References

- L. Breiman (2001), "Random Forests", Machine Learning 45(1), 5-32.
- scikit-learn User Guide, Random Forests and Randomized Tree Ensembles; RandomForestClassifier documentation.
- M. Koklu and I. A. Ozkan (2020), "Multiclass classification of dry beans using computer vision and machine learning techniques", Computers and Electronics in Agriculture 174. UCI Machine Learning Repository, Dry Bean Dataset (id 602).

<div class="pagebreak"></div>

## Appendix A: Key code

These excerpts are pulled from `src/` each time the report is built, so they match the code that produced the results.

```python
# src/tree.py, DecisionTreeClassifier._search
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
```

```python
# src/tree.py, DecisionTreeClassifier._best_split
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
```

```python
# src/forest.py, RandomForestClassifier._oob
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
```
