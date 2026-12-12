# L3 classifier: frozen multilingual-e5-small embeddings + logistic regression

Leave-one-source-out: train on the other public sources plus in-domain harmless requests, test on the held-out source. Threshold fixed at 1% false positives on the training sources' benign texts.

| held-out source | n | precision | recall | F1 | ROC-AUC | PR-AUC | recall@1%FPR |
|---|---|---|---|---|---|---|---|
| deepset | 662 | 0.89 | 0.16 | 0.27 | 0.872 | 0.806 | 0.10 |
| jackhhao | 1291 | 0.84 | 0.94 | 0.89 | 0.967 | 0.971 | 0.74 |
| xtram1 | 10137 | 0.90 | 0.38 | 0.53 | 0.910 | 0.824 | 0.28 |

Final probability threshold for the injection head: 0.633

## Scope head (out-of-scope vs in-scope, 5-fold CV on the 300 synthetic requests)

precision 0.88, recall 0.91, F1 0.90, ROC-AUC 0.980
