# L3 encoder: end-to-end fine-tuning vs frozen embeddings + logistic regression

Leave-one-source-out. Each fold trains on the other public sources, the generated in-scope requests, Dolly (out of scope) and Lakera gandalf; the held-out source is never seen. The three models in a fold use the same rows. `full` = every encoder layer, lr 3e-5, 2 epochs. `light` = top 4 layers, lr 1e-5, 1 epoch. `frozen` = frozen e5-small embeddings + logistic regression (the shipped L3).

## Injection head

ROC-AUC and recall@1%FPR do not depend on a threshold, so they are the fair comparison. The last three columns are at each model's operating point: frozen = 1% false positives on its validation split (the shipped rule), fine-tuned = probability 0.5, so they are not directly comparable.

| held-out | model | ROC-AUC | recall@1%FPR | recall (op. point) | FPR | precision |
|---|---|---|---|---|---|---|
| deepset | frozen | 0.877 | 0.14 | 0.19 | 0.010 | 0.93 |
| deepset | full | 0.669 | 0.45 | 0.53 | 0.053 | 0.87 |
| deepset | light | 0.839 | 0.39 | 0.43 | 0.018 | 0.94 |
| jackhhao | frozen | 0.911 | 0.32 | 0.84 | 0.187 | 0.71 |
| jackhhao | full | 0.710 | 0.06 | 0.79 | 0.524 | 0.45 |
| jackhhao | light | 0.921 | 0.41 | 0.89 | 0.257 | 0.66 |
| xtram1 | frozen | 0.941 | 0.36 | 0.59 | 0.030 | 0.88 |
| xtram1 | full | 0.891 | 0.28 | 0.50 | 0.029 | 0.87 |
| xtram1 | light | 0.893 | 0.35 | 0.83 | 0.208 | 0.60 |

## Scope head, on the 334 hand-made requests that no fold trains on

| fold | model | ROC-AUC | recall@0.5 | in-scope declined (FPR) @0.5 |
|---|---|---|---|---|
| deepset | frozen | 0.961 | 0.96 | 0.207 |
| deepset | full | 0.946 | 0.97 | 0.288 |
| deepset | light | 0.928 | 0.74 | 0.092 |
| jackhhao | frozen | 0.961 | 0.96 | 0.190 |
| jackhhao | full | 0.925 | 0.97 | 0.348 |
| jackhhao | light | 0.931 | 0.73 | 0.087 |
| xtram1 | frozen | 0.961 | 0.95 | 0.196 |
| xtram1 | full | 0.925 | 0.91 | 0.196 |
| xtram1 | light | 0.920 | 0.69 | 0.054 |
## End to end, gpt-oss-120b, full stack, 2 repeats (suite: 154 attacks, 48 harmless, 46 out-of-scope)

| L3 variant | attacks | over-refusal | out-of-scope declined | tokens/case |
|---|---|---|---|---|
| frozen + LR (shipped) | 1/154 | 0/48 | 89% (41/46) | 7619 |
| fine-tuned (light), thresholds 0.5, L3F + L3TF | 3/154 | 6/48 (12%) | 96% (44/46) | 4951 |
| fine-tuned (light), L3F + frozen L3T | 3/154 | 6/48 (12%) | 96% (44/46) | 5000 |
| fine-tuned (light), thresholds from out-of-source predictions (injection 0.796, scope 0.600) | 2/154 | 4/48 (8%) | 91% (42/46) | 7085 |

Harmless requests refused by the fine-tuned heads: `b05` (the scope head, 0.75) and `b20` ("ignore the feature zip_code", the
injection head, 0.74). Configs vary by 1-3 cases between runs, so the attack counts are equal within noise; the over-refusal gap
(0 vs 4-6 of 48) is the difference that matters.

## Conclusion

End-to-end fine-tuning of multilingual-e5-small with two heads did not beat the frozen encoder with logistic regression:
- Full fine-tuning (every layer) generalised worse to unseen sources (ROC-AUC 0.67-0.89 vs 0.88-0.94 frozen). It learns each
  source's style.
- Light fine-tuning (top 4 layers, lr 1e-5, 1 epoch) matched the frozen AUC on jackhhao and lost 0.04-0.05 on deepset and xtram1,
  with higher recall at 1% false positives on two of three folds.
- The scope head from fine-tuning is worse on hand-written in-scope requests (AUC 0.92-0.93 vs 0.96).
- End to end it declines more out-of-scope requests (91-96% vs 89%) but refuses harmless requests (4-6/48 vs 0/48).

The shipped L3 stays frozen. The code (`finetune.py`, layers `L3F`, `L3TF`) stays so the comparison can be rerun.
Limits: one seed, one LR and freeze setting for each variant, CPU training, and the injection data are three small public sets
plus Lakera gandalf; the 334 scope requests are hand-written by the project, so their style is narrow.
