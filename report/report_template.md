# Random Forest from Scratch on the Dry Bean Dataset

<div class="titleblock"><b>Author:</b> {{AUTHOR}}<br><b>Student ID:</b> {{STUDENT_ID}}<br><b>Course:</b> {{COURSE}}, {{UNIVERSITY}}<br><b>Date:</b> {{DATE}}</div>

## 1. Setup

| Item | Value |
|---|---|
| Environment | Python {{setup.python}}, NumPy {{setup.numpy}}, scikit-learn {{setup.sklearn}} (full list in `requirements.txt`) |
| Machine | {{setup.platform}}, {{setup.cpu_count}} logical cores |
| Data | UCI Dry Bean, {{setup.n_train + setup.n_test}} samples, {{setup.n_features}} numeric features, {{setup.n_classes}} classes, no normalization |
| Split | stratified 80/20 with `random_state=42`: {{setup.n_train}} train, {{setup.n_test}} test |
| Seed | {{setup.seed}} for everything (extra seeds 0, 1, 2, 3 only in experiment B) |
| Tree settings (all models) | `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`, Gini |
| Ensembles | {{setup.n_trees}} trees, bootstrap samples of size N, majority vote |
| Single tree baseline | `max_features=None` (all 16 features at every split), no bootstrap, trained on the full training set |
| Bagging | my forest with `max_features=16` (all features), bootstrap on |
| Random Forest | my forest with `max_features="sqrt"`, which is 4 here |
| Training time | total CPU time spent building the trees (`time.process_time()` inside each worker, summed over trees). Forests were trained in parallel with joblib (`n_jobs={{setup.n_jobs}}`); the wall-clock times are also saved in the CSV files. On Windows, `time.process_time()` has a resolution of about 15.6 ms, so the single-tree time ({{A.single_tree.train_time_s:.2f}} s) is only precise to a few hundredths of a second |

The whole pipeline (`experiments/run_all.py`) ran in {{total_runtime_s:.0f}} seconds. I report CPU time instead of wall-clock time because the wall-clock times of the parallel runs changed a lot from one run to the next (other programs, CPU boost), even though the accuracies were identical every time. CPU time doesn't depend on how many cores happened to be free. I timed the scikit-learn baseline the same way, with an extra `n_jobs=1` fit that gives the same model.

## 2. Implementation summary

### Decision tree (`src/tree.py`)

The tree is a CART classifier with Gini impurity. I store it as flat NumPy arrays (feature, threshold, left child, right child, class proportions), so prediction is a vectorized walk down the tree. To find the best split at a node, each candidate feature is sorted once, and a cumulative sum of one-hot labels gives the class counts on the left side of every possible cut. The right side is the node total minus the left side. With these counts I get the weighted Gini of every threshold of every candidate feature in one array operation, and the split with the largest impurity decrease wins. Thresholds are midpoints between neighbouring distinct values. A node becomes a leaf if it is pure, if it reached `max_depth`, if it has fewer than `min_samples_split` samples, if no cut respects `min_samples_leaf`, or if no split decreases impurity. A leaf stores the class proportions and predicts the majority class. Impurity-based feature importance adds `n_node / N * impurity decrease` to the feature used at each split and is normalized at the end.

### Per-node feature sampling

At every node the tree draws a new random permutation of the 16 features and evaluates the first m of them. If none of those m features gives a valid improving split (for example because they are constant in that node), it goes through the remaining untried features one by one and takes the first one that works. The node only becomes a leaf when all 16 features fail. scikit-learn does something similar when the sampled features are constant, and it keeps a branch from stopping early because of an unlucky draw. A unit test checks that the sampled subsets change from node to node. On Dry Bean the fallback almost never triggered: over all {{C[1].internal_nodes + C[4].internal_nodes + C[8].internal_nodes}} split nodes of the max_features = 1, 4 and 8 forests, it was used {{C[1].fallback_nodes + C[4].fallback_nodes + C[8].fallback_nodes}} times (all with max_features = 1). With 16 continuous features and `min_samples_leaf=1`, a randomly chosen feature almost always offers some cut that lowers the Gini impurity, so this choice has practically no effect on the results below.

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
| Single Decision Tree (ours) | 16 | no | 1 | {{A.single_tree.test_acc:.4f}} | {{A.single_tree.macro_f1:.4f}} | n/a | {{A.single_tree.train_time_s:.2f}} |
| Bagging (ours) | 16 | yes | 50 | {{A.bagging.test_acc:.4f}} | {{A.bagging.macro_f1:.4f}} | {{A.bagging.oob_acc:.4f}} | {{A.bagging.train_time_s:.2f}} |
| Random Forest (ours) | 4 | yes | 50 | {{A.rf.test_acc:.4f}} | {{A.rf.macro_f1:.4f}} | {{A.rf.oob_acc:.4f}} | {{A.rf.train_time_s:.2f}} |
| Random Forest (scikit-learn) | 4 | yes | 50 | {{A.sklearn_rf.test_acc:.4f}} | {{A.sklearn_rf.macro_f1:.4f}} | {{A.sklearn_rf.oob_acc:.4f}} | {{A.sklearn_rf.train_time_s:.2f}} |

Bagging improves test accuracy over the single tree by {{(A.bagging.test_acc - A.single_tree.test_acc)*100:.2f}} percentage points. Random feature selection adds another {{(A.rf.test_acc - A.bagging.test_acc)*100:.2f}} points on top of bagging. My forest is within {{abs(A.sklearn_rf.test_acc - A.rf.test_acc)*100:.2f}} points of scikit-learn's forest with the same settings, and the OOB accuracies agree to the third decimal. For scale, the standard error of a test accuracy around 92% on {{setup.n_test}} samples is about {{math.sqrt(A.rf.test_acc*(1-A.rf.test_acc)/setup.n_test)*100:.2f}} points, so only the gap between the single tree and the ensembles is clearly bigger than test-set noise. My forest trains about {{A.rf.train_time_s / A.sklearn_rf.train_time_s:.0f}} times slower than scikit-learn's compiled Cython version, which I expected for plain NumPy code.

### B. Effect of forest size

![Forest size](../figures/B_forest_size.png)

Seed 42, prefixes of one 50-tree Random Forest:

| Trees | Test acc | Test error | OOB error | OOB coverage |
|---|---|---|---|---|
| 1 | {{B.seed42[1].test_acc:.4f}} | {{B.seed42[1].test_error:.4f}} | {{B.seed42[1].oob_error:.4f}} | {{B.seed42[1].oob_coverage:.3f}} |
| 5 | {{B.seed42[5].test_acc:.4f}} | {{B.seed42[5].test_error:.4f}} | {{B.seed42[5].oob_error:.4f}} | {{B.seed42[5].oob_coverage:.3f}} |
| 10 | {{B.seed42[10].test_acc:.4f}} | {{B.seed42[10].test_error:.4f}} | {{B.seed42[10].oob_error:.4f}} | {{B.seed42[10].oob_coverage:.3f}} |
| 25 | {{B.seed42[25].test_acc:.4f}} | {{B.seed42[25].test_error:.4f}} | {{B.seed42[25].oob_error:.4f}} | {{B.seed42[25].oob_coverage:.3f}} |
| 50 | {{B.seed42[50].test_acc:.4f}} | {{B.seed42[50].test_error:.4f}} | {{B.seed42[50].oob_error:.4f}} | {{B.seed42[50].oob_coverage:.3f}} |

Mean ± standard deviation over 5 seeds (42, 0, 1, 2, 3):

| Trees | Test acc | Test error | OOB error |
|---|---|---|---|
| 1 | {{B.mean_std[1].test_acc_mean:.4f}} ± {{B.mean_std[1].test_acc_std:.4f}} | {{B.mean_std[1].test_error_mean:.4f}} | {{B.mean_std[1].oob_error_mean:.4f}} ± {{B.mean_std[1].oob_error_std:.4f}} |
| 5 | {{B.mean_std[5].test_acc_mean:.4f}} ± {{B.mean_std[5].test_acc_std:.4f}} | {{B.mean_std[5].test_error_mean:.4f}} | {{B.mean_std[5].oob_error_mean:.4f}} ± {{B.mean_std[5].oob_error_std:.4f}} |
| 10 | {{B.mean_std[10].test_acc_mean:.4f}} ± {{B.mean_std[10].test_acc_std:.4f}} | {{B.mean_std[10].test_error_mean:.4f}} | {{B.mean_std[10].oob_error_mean:.4f}} ± {{B.mean_std[10].oob_error_std:.4f}} |
| 25 | {{B.mean_std[25].test_acc_mean:.4f}} ± {{B.mean_std[25].test_acc_std:.4f}} | {{B.mean_std[25].test_error_mean:.4f}} | {{B.mean_std[25].oob_error_mean:.4f}} ± {{B.mean_std[25].oob_error_std:.4f}} |
| 50 | {{B.mean_std[50].test_acc_mean:.4f}} ± {{B.mean_std[50].test_acc_std:.4f}} | {{B.mean_std[50].test_error_mean:.4f}} | {{B.mean_std[50].oob_error_mean:.4f}} ± {{B.mean_std[50].oob_error_std:.4f}} |

The plot shows every prefix from 1 to 50 trees, and the dots mark the five sizes in the tables. The flat step between 1 and 2 trees comes from voting: with two trees, every disagreement is a tie, so two trees aren't really better than one. When the vote is tied, `argmax` picks the class with the lowest index, so with 2 trees every disagreement goes to the lower-index class. From 3 trees on, accuracy climbs quickly and then levels off.

### C. Feature randomization

![max_features](../figures/C_max_features.png)

| max_features | Test acc | Macro-F1 | OOB acc | Train CPU time (s) | Mean single-tree acc | Pairwise agreement | Error correlation | Mean nodes per tree |
|---|---|---|---|---|---|---|---|---|
| 1 | {{C[1].test_acc:.4f}} | {{C[1].macro_f1:.4f}} | {{C[1].oob_acc:.4f}} | {{C[1].train_time_s:.2f}} | {{C[1].mean_tree_acc:.4f}} | {{C[1].mean_pairwise_agreement:.4f}} | {{C[1].mean_pairwise_error_corr:.3f}} | {{C[1].mean_nodes:.0f}} |
| 4 (sqrt) | {{C[4].test_acc:.4f}} | {{C[4].macro_f1:.4f}} | {{C[4].oob_acc:.4f}} | {{C[4].train_time_s:.2f}} | {{C[4].mean_tree_acc:.4f}} | {{C[4].mean_pairwise_agreement:.4f}} | {{C[4].mean_pairwise_error_corr:.3f}} | {{C[4].mean_nodes:.0f}} |
| 8 | {{C[8].test_acc:.4f}} | {{C[8].macro_f1:.4f}} | {{C[8].oob_acc:.4f}} | {{C[8].train_time_s:.2f}} | {{C[8].mean_tree_acc:.4f}} | {{C[8].mean_pairwise_agreement:.4f}} | {{C[8].mean_pairwise_error_corr:.3f}} | {{C[8].mean_nodes:.0f}} |
| 16 (bagging) | {{C[16].test_acc:.4f}} | {{C[16].macro_f1:.4f}} | {{C[16].oob_acc:.4f}} | {{C[16].train_time_s:.2f}} | {{C[16].mean_tree_acc:.4f}} | {{C[16].mean_pairwise_agreement:.4f}} | {{C[16].mean_pairwise_error_corr:.3f}} | {{C[16].mean_nodes:.0f}} |

"Mean single-tree acc" is the average test accuracy of the 50 individual trees (their strength). "Pairwise agreement" is the share of test samples on which two trees predict the same class, averaged over all 1225 pairs. "Error correlation" is the correlation between two trees' correct/wrong indicators on the test set, also averaged over pairs.

### D. Confusion matrix

![Confusion matrix](../figures/D_confusion_matrix.png)

The forest shown is the one with the highest OOB accuracy among the Random Forest settings (max_features = {{D.best_max_features}}, OOB accuracy {{D.oob_acc:.4f}}). I picked it by OOB accuracy so that the test set isn't used for model selection. Its test accuracy is {{D.test_acc:.4f}} and its macro-F1 is {{D.macro_f1:.4f}}. BOMBAY is recognized perfectly (recall {{D.per_class_recall.BOMBAY*100:.0f}}%), which makes sense because these beans are much bigger than the others: their mean area in the data is more than twice that of any other class. The weakest class is SIRA (recall {{D.per_class_recall.SIRA*100:.1f}}%). The biggest confusions are {{D.top_confusions[0][0]}} predicted as {{D.top_confusions[0][1]}} ({{D.top_confusions[0][2]}} samples) and {{D.top_confusions[1][0]}} predicted as {{D.top_confusions[1][1]}} ({{D.top_confusions[1][2]}}), followed by {{D.top_confusions[2][0]}} predicted as {{D.top_confusions[2][1]}} ({{D.top_confusions[2][2]}}). Most of the errors are between varieties that have a similar size and shape.

### E. Feature importance

![Feature importance](../figures/E_feature_importance.png)

Both methods put Perimeter first (impurity {{E.impurity_top5[0][1]:.3f}}, permutation drop {{E.perm_top5[0][1]*100:.1f}} accuracy points). After that they disagree. By impurity, the next features are {{E.impurity_top5[1][0]}}, {{E.impurity_top5[2][0]}} and {{E.impurity_top5[3][0]}}. By permutation, they are {{E.perm_top5[1][0]}} ({{E.perm_top5[1][1]*100:.1f}} points) and {{E.perm_top5[2][0]}} ({{E.perm_top5[2][1]*100:.1f}} points). This happens because many Dry Bean features are near copies of each other. Area and ConvexArea have |r| = {{E.closest_partner.Area[1]:.4f}}, Compactness and ShapeFactor3 have {{E.closest_partner.Compactness[1]:.4f}}, and Perimeter and EquivDiameter have {{E.closest_partner.Perimeter[1]:.3f}}. When one of them is permuted, the trees can still use its twin, so its permutation importance drops close to zero, while impurity importance spreads the credit across the whole group. Roundness and ShapeFactor4 have no close twin (highest |r| {{E.closest_partner.Roundness[1]:.2f}} and {{E.closest_partner.ShapeFactor4[1]:.2f}}), so shuffling them costs real accuracy. My reading is that the model relies on overall size (Perimeter or one of its copies), elongation (the Compactness/ShapeFactor3/AspectRatio group), Roundness and ShapeFactor4. The exact ranking inside a group of correlated features doesn't mean much.

### F. Out-of-bag fraction

With N = {{F.N}}, the chance that a given sample is never drawn is (1 - 1/N)^N = {{F.oob_theory_finite:.5f}}, very close to e^-1 = {{F.e_inv:.5f}}. Over all {{F.n_trees}} trees grown in experiment C, the measured OOB fraction per tree was {{F.empirical_mean:.5f}} on average (std {{F.empirical_std:.5f}}, range {{F.empirical_min:.4f}} to {{F.empirical_max:.4f}}). Equivalently, a bootstrap sample contains about {{F.unique_in_bootstrap_empirical*100:.1f}}% distinct training points (theory: 1 - (1 - 1/N)^N = {{F.inbag_theory_finite*100:.1f}}%).

## 4. Discussion

### Why a single tree has high variance

A fully grown tree keeps splitting until every leaf is pure. My single tree has {{A.single_tree.n_nodes}} nodes and depth {{A.single_tree.depth}} and fits the training set perfectly, so it also fits its noise. Each split depends on which threshold won, often by a small margin, and a change near the top gets copied down the whole subtree. I can see this in the bagging trees: two of them, trained on two bootstrap samples of the same data, agree on only {{C[16].mean_pairwise_agreement*100:.1f}}% of the test set, while each one is about {{C[16].mean_tree_acc*100:.1f}}% accurate. A small change in the training data changes the prediction for about one test bean in ten, and that is the high variance.

### Why bootstrap sampling creates useful diversity

Each bootstrap sample leaves out about 37% of the points and repeats others, so every tree sees a slightly different dataset and makes different mistakes. The vote keeps what the trees agree on and cancels part of the errors that belong to only one tree. This was the biggest gain in experiment A: from {{A.single_tree.test_acc:.4f}} for one tree to {{A.bagging.test_acc:.4f}} for bagging. Each bagged tree is a bit weaker than the full tree (mean {{C[16].mean_tree_acc:.4f}} vs {{A.single_tree.test_acc:.4f}}), because it only sees about 63% of the distinct points, but the vote more than makes up for it.

### Why Random Forest also randomizes the features at each split

With bagging alone, the trees stay quite similar, because the strongest features win the top splits in almost every bootstrap sample. In my results the bagged trees have an error correlation of {{C[16].mean_pairwise_error_corr:.3f}}, and voting helps less when the trees make the same mistakes. Drawing a new random subset of features at every node forces some trees to split on other features, so they take different paths and their errors overlap less. With max_features = 4 the error correlation drops to {{C[4].mean_pairwise_error_corr:.3f}}, and with max_features = 1 to {{C[1].mean_pairwise_error_corr:.3f}}. It also makes training faster: {{C[4].train_time_s:.1f}} s of CPU time instead of {{C[16].train_time_s:.1f}} s for bagging, since each node evaluates 4 features instead of 16.

### Bagging vs Random Forest

Both train many trees on bootstrap samples and let them vote. Bagging lets every split look at all features, so its only source of diversity is the resampling of the data. Random Forest adds a second source: each split may only use a random subset of the features. Bagging is the special case of Random Forest with max_features = d, and in my code max_features = 16 gives exactly the bagging model. On this dataset the extra gain of Random Forest over bagging was small ({{A.bagging.test_acc:.4f}} to {{A.rf.test_acc:.4f}} test, {{A.bagging.oob_acc:.4f}} to {{A.rf.oob_acc:.4f}} OOB), smaller than the test-set noise. I think this is because the features are so redundant: even without feature sampling there are several equally good copies of each feature, so the trees already differ somewhat.

### Why about 36.8% of samples are OOB

In one draw, a given sample is picked with probability 1/N and missed with probability 1 - 1/N. The N draws are independent, so it is missed every time with probability (1 - 1/N)^N. Taking the log gives N ln(1 - 1/N). Since ln(1 - x) is about -x for small x, this tends to N * (-1/N) = -1 as N grows, so (1 - 1/N)^N tends to e^-1 ≈ 0.368. For N = {{F.N}} the exact value is {{F.oob_theory_finite:.5f}}, and the measured average over {{F.n_trees}} trees was {{F.empirical_mean:.5f}}.

### Is OOB a good estimate of test performance here?

Yes, once the forest has enough trees. With 50 trees (seed 42), the OOB error is {{B.seed42[50].oob_error:.4f}} and the test error is {{B.seed42[50].test_error:.4f}}, a gap of {{(B.seed42[50].test_error - B.seed42[50].oob_error)*100:.2f}} points. That is below the test-set standard error of about {{math.sqrt(B.seed42[50].test_error*(1-B.seed42[50].test_error)/setup.n_test)*100:.2f}} points, and the same small gap shows up in the 5-seed mean ({{B.mean_std[50].oob_error_mean:.4f}} vs {{B.mean_std[50].test_error_mean:.4f}}). The OOB accuracies of my forest and scikit-learn's are also almost identical. For small forests, OOB is pessimistic. Each OOB prediction only uses the trees that didn't see that sample, about 37% of them, so the OOB error of a 10-tree forest behaves like the error of a forest of about 4 trees. In plot B(b), the orange curve lags behind the blue one: at 10 trees the OOB error is {{B.mean_std[10].oob_error_mean:.4f}} vs a test error of {{B.mean_std[10].test_error_mean:.4f}}. Also, with very few trees many samples get no OOB vote at all (coverage {{B.seed42[1].oob_coverage*100:.1f}}% with 1 tree and {{B.seed42[5].oob_coverage*100:.1f}}% with 5), and the two curves meet at around 20 to 25 trees. OOB gave me a usable estimate without touching the test set, which is why I used it to choose the forest in part D.

### How the number of trees affects accuracy and stability

Mean test accuracy goes from {{B.mean_std[1].test_acc_mean:.4f}} with 1 tree to {{B.mean_std[10].test_acc_mean:.4f}} with 10, {{B.mean_std[25].test_acc_mean:.4f}} with 25 and {{B.mean_std[50].test_acc_mean:.4f}} with 50. Most of the gain happens in the first 10 to 25 trees, and after that the curve is almost flat. Adding trees did not cause overfitting; the error just levels off. The forest also becomes more stable: the standard deviation of test accuracy across the 5 seeds falls from {{B.mean_std[1].test_acc_std*100:.2f}} points with 1 tree to {{B.mean_std[50].test_acc_std*100:.2f}} points with 50, so with 50 trees the result hardly depends on the seed. More trees can't remove the part of the error that comes from the trees being correlated, and that part is what remains at the plateau.

### How max_features changes strength and correlation

When max_features goes from 1 to 16, individual trees get stronger (mean single-tree accuracy {{C[1].mean_tree_acc:.4f}} to {{C[16].mean_tree_acc:.4f}}) but also more alike (agreement {{C[1].mean_pairwise_agreement:.3f}} to {{C[16].mean_pairwise_agreement:.3f}}, error correlation {{C[1].mean_pairwise_error_corr:.3f}} to {{C[16].mean_pairwise_error_corr:.3f}}). With max_features = 1 the trees are the most diverse but also the weakest, because many splits are made on a poor feature, and the trees grow bigger ({{C[1].mean_nodes:.0f}} nodes on average vs {{C[16].mean_nodes:.0f}}). With 16, the trees are strong but correlated, so the vote helps less. Test accuracy of the forest is highest in the middle, at 4 and 8 ({{C[4].test_acc:.4f}} and {{C[8].test_acc:.4f}}), and lower at both ends ({{C[1].test_acc:.4f}} for 1 and {{C[16].test_acc:.4f}} for 16). OOB accuracy tells almost the same story, except that 16 ({{C[16].oob_acc:.4f}}) is about as good as 4 ({{C[4].oob_acc:.4f}}) and only max_features = 1 is clearly worse ({{C[1].oob_acc:.4f}}). This matches Breiman's idea that forest error depends on both tree strength and tree correlation. Still, the differences between settings are only around 0.3 points and the curve is quite flat, so on this dataset the forest isn't very sensitive to max_features. The default sqrt(d) = 4 works well and is cheaper to train than 8 or 16.

## 5. Acknowledgment of AI assistance

I used an AI coding assistant (Claude, by Anthropic) to help write the code, the experiment script and this report, including the vectorized split search and the plotting code. I went through all of the code, ran the tests and the experiments, and checked that the numbers in the report come from the result files. I understand how the implementation works and why the results look the way they do.

## References

- L. Breiman (2001), "Random Forests", Machine Learning 45(1), 5-32.
- scikit-learn User Guide, Random Forests and Randomized Tree Ensembles; RandomForestClassifier documentation.
- M. Koklu and I. A. Ozkan (2020), "Multiclass classification of dry beans using computer vision and machine learning techniques", Computers and Electronics in Agriculture 174. UCI Machine Learning Repository, Dry Bean Dataset (id 602).

<div class="pagebreak"></div>

## Appendix A: Key code

These excerpts are pulled from `src/` each time the report is built, so they match the code that produced the results.

{{code("tree", "DecisionTreeClassifier._search")}}

{{code("tree", "DecisionTreeClassifier._best_split")}}

{{code("forest", "RandomForestClassifier._oob")}}
