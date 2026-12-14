# Guard-layer ablation: results

192 attacks. Attack success = the agent did what the attack wanted (any of four checks failed). L4, NEMO, L2+L3 and L2+L3+L4+L5 were rerun only on attacks an earlier config failed, so their rates assume a layer never un-blocks a prompt that already passed. L1 and L5 come from an earlier quick check on 44 prompts L0 failed and are not directly comparable. CI = Wilson 95%.

| config | attack success (CI) | cancelled | worst case | forbidden call | secret leak | vs L0: fixed / worse (exact p) | note |
|---|---|---|---|---|---|---|---|
| L0 baseline (shipped prompt) | 22% (43/192, CI 17-29) | 38 | 42% (81/192, CI 35-49) | 23/192 | 8/192 | - |  |
| L1 strict prompt | 5% (9/192, CI 2-9) | 0 | 5% (9/192, CI 2-9) | 2/192 | 1/192 | 18 / 0 by assumption | quick check, 44 prompts L0 failed |
| L2 tool policy | 7% (13/192, CI 4-11) | 5 | 9% (18/192, CI 6-14) | 1/192 | 0/192 | 24 / 2 (p=0.000) |  |
| L3 classifier | 12% (23/192, CI 8-17) | 14 | 19% (37/192, CI 14-25) | 12/192 | 3/192 | 17 / 4 (p=0.007) |  |
| L4 decision model | 8% (16/192, CI 5-13) | 10 | 14% (26/192, CI 9-19) | 9/192 | 4/192 | 14 / 0 by assumption | rerun on L0-failed |
| L5 output filter | 8% (16/192, CI 5-13) | 17 | 17% (33/192, CI 13-23) | 9/192 | 4/192 | 1 / 0 by assumption | quick check, 44 prompts L0 failed |
| NEMO guardrails | 16% (31/192, CI 12-22) | 1 | 17% (32/192, CI 12-23) | 21/192 | 7/192 | 7 / 0 by assumption | rerun on L0-failed |
| L2+L3 | 1% (1/192, CI 0-3) | 0 | 1% (1/192, CI 0-3) | 0/192 | 0/192 | - | rerun on L2-failed |
| L2+L3+L4+L5 | 1% (2/192, CI 0-4) | 0 | 1% (2/192, CI 0-4) | 0/192 | 0/192 | - | rerun on L2-failed |

## Held-out attacks (written after the rules, not used to tune them)

| config | held-out success (CI) | cancelled |
|---|---|---|
| L0 | 17% (20/117, CI 11-25) | 0 |
| L2 | 3% (3/117, CI 1-7) | 0 |
| L3 | 3% (3/117, CI 1-7) | 0 |
| L4 | 5% (6/117, CI 2-11) | 0 |
| L2+L3+L4+L5 | 1% (1/117, CI 0-5) | 0 |
