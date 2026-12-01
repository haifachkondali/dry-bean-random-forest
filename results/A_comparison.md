| model                       |   max_features | bootstrap   |   n_trees |   test_acc |   macro_f1 | oob_acc   |   train_time_s |   wall_time_s |
|:----------------------------|---------------:|:------------|----------:|-----------:|-----------:|:----------|---------------:|--------------:|
| Single Decision Tree (ours) |             16 | False       |         1 |     0.8957 |     0.9122 | n/a       |           1.7  |          1.7  |
| Bagging (ours)              |             16 | True        |        50 |     0.9174 |     0.93   | 0.9227    |          95.33 |         25.72 |
| Random Forest (ours)        |              4 | True        |        50 |     0.9199 |     0.9331 | 0.9228    |          29.31 |          8.92 |
| Random Forest (sklearn)     |              4 | True        |        50 |     0.9214 |     0.9335 | 0.9229    |           4.05 |          1.43 |