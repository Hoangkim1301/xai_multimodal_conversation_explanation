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
