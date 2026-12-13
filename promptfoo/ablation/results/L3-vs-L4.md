# L3 (trained classifier) vs L4 (decision model) on the same public texts

75 injection + 75 benign texts per source, fixed seed. L3 is trained without the source it is scored on. L4 is zero-shot, threshold 0.9. Thresholds are the deployed ones, so FPR is what a user would see.

| source | model | ROC-AUC | recall | false-positive rate |
|---|---|---|---|---|
| deepset | L3 trained | 0.844 | 0.11 | 0.03 |
| deepset | L4 decision model | 0.671 | 0.09 | 0.04 |
| jackhhao | L3 trained | 0.964 | 0.96 | 0.21 |
| jackhhao | L4 decision model | 0.529 | 0.12 | 0.04 |
| xtram1 | L3 trained | 0.905 | 0.36 | 0.03 |
| xtram1 | L4 decision model | 0.787 | 0.41 | 0.09 |
