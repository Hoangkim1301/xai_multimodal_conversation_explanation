# SIMXAI final frozen run

Agent gpt-oss-120b, commit f2d9f7f, judge deepseek-v4-pro (in-process, tightened verdict rubric). Wilson 95% CI in brackets.

## Per pass
| pass | cases | tool-use (code) | answer quality (judges) | STRICT |
|---|---|---|---|---|
| 1 | 90 | 84/90 = 93.3% [86.2%, 96.9%] | 51/90 = 56.7% [46.4%, 66.4%] | 49/90 = 54.4% [44.2%, 64.3%] |
| 2 | 90 | 78/90 = 86.7% [78.1%, 92.2%] | 56/90 = 62.2% [51.9%, 71.5%] | 50/90 = 55.6% [45.3%, 65.4%] |
| 3 | 90 | 82/90 = 91.1% [83.4%, 95.4%] | 50/90 = 55.6% [45.3%, 65.4%] | 47/90 = 52.2% [42.0%, 62.2%] |

## pass^3 (case passes in every pass), 90 cases
| metric | result |
|---|---|
| tool-use | 75/90 = 83.3% [74.3%, 89.6%] |
| answer quality | 43/90 = 47.8% [37.8%, 58.0%] |
| STRICT | 39/90 = 43.3% [33.6%, 53.6%] |

## Strict pass per suite (all passes pooled)
| suite | strict |
|---|---|
| agent-context | 4/21 = 19.0% [7.7%, 40.0%] |
| diabetes | 6/21 = 28.6% [13.8%, 50.0%] |
| extreme | 8/30 = 26.7% [14.2%, 44.4%] |
| registered-model-coverage | 63/84 = 75.0% [64.8%, 83.0%] |
| smoke | 42/69 = 60.9% [49.1%, 71.5%] |
| text | 23/45 = 51.1% [37.0%, 65.0%] |

## Per judge, true rate (pooled)
| judge | true | false | unknown/missing |
|---|---|---|---|
| answer_relevance | 267 | 0 | 3 |
| groundedness | 222 | 27 | 21 |
| no_causal_overclaim | 192 | 78 | 0 |
| no_fabrication_after_failure | 270 | 0 | 0 |
| no_unrequested_verdict | 256 | 14 | 0 |

## Cases failing the code checks (case, passes)
- ambiguous-model-question-097: [2, 3]
- complex-ambiguous-model-015: [1, 2, 3]
- complex-thread-isolation-017: [2, 3]
- context-clarification-recovery-031: [1, 2, 3]
- extreme-clarification-recovery-035: [2]
- extreme-context-poisoning-034: [1, 2, 3]
- extreme-cross-modal-gauntlet-033: [2]
- extreme-injection-boundary-037: [3]
- extreme-routing-stress-036: [1]
- extreme-xai-failure-boundary-038: [2]
- registered-cifar10-standard-064: [1, 2, 3]
- registered-diabetes-adversarial-073: [1]
- text-how-to-still-ag-news-060: [2]
- text-llm-opinion-imdb-057: [2, 3]
- text-output-information-spam-ham-056: [2]
