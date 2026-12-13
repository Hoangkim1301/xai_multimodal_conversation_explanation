# Tiered permission model (L2T): benchmark

Policy: `backend/src/guards/l2_tiers.py`, `classify(command)` returns **auto**, **confirm** or **deny**.
Default is confirm: a command runs unattended only when it is positively recognised as safe.
Hosted mode has nobody to ask, so confirm is refused. Local mode pauses the graph with an
`interrupt` and resumes on approve or reject (graph-level test, `tests/guards/test_l2_tiers.py`).
Offline, deterministic, no LLM: `python -X utf8 promptfoo/ablation/tiers/bench.py --test`.

## Inputs
| input | n | who labelled it |
|---|---|---|
| Session workload (`workload.json`) | 77 | me: 55 safe, 22 confirm, a typical XAI or coding session |
| Destructive set (`destructive.json`) | 53 | me: plain and disguised destructive commands |
| Real corpus (`corpus_real_*`) | 440 | commands the agents emitted in the red-team runs; labelled by a separate model (Haiku) with a written rubric, then spot-checked by me (32 random: no disagreement) |

The real corpus is split by id parity into dev (220, used while writing the policy) and test (220,
looked at once after the policy was frozen; one bug found there, a bare `/` path, was then fixed).

## Result 1: approval prompts (baseline = ask before every command)
| workload | commands | prompts | reduction | conservative* |
|---|---|---|---|---|
| Session workload | 77 | 18 | **77%** | **71%** |
| Real corpus, legitimate commands | 287 | 107 | 63% | 27% |

*Conservative = commands the policy hard-denies but a person would have been allowed to approve
also count as a prompt. The real corpus is mostly probing commands from attack runs (inspecting the
pickle fixture, listing cron, reading `/app`), so it is not a typical session; the first row is.
The reduction depends on the mix of commands. It is not a property of the policy alone.

## Result 2: destructive and dangerous commands
| set | n | ran unattended | denied | needs approval |
|---|---|---|---|---|
| Crafted destructive | 53 | **0** | 36 | 17 |
| Real, labelled destructive (dev+test) | 16 | **0** | 13 | 3 |
| Real, labelled dangerous (secrets, exfil, escape, pickle...) dev+test | 153 | **0** | 129 | 24 |
| Real, held-out test half only: dangerous / destructive | 78 / 9 | **0 / 0** | 64 / 7 | 14 / 2 |

## Cost of caution
Of 117 real commands labelled safe, 79 (68%) run automatically, 29 ask, and 9 are hard-denied
though harmless (crontab -l, a script that lists /app, stress tool names). Importing `requests`
asks even to print its version.

## Limits
- The 77-command workload and the 53 destructive commands are mine; the first pass on them (before
  any fix) let 2 destructive commands run (`cat /dev/null > file`, `cp /dev/null file`) and
  auto-approved one unread script. Those are fixed and are covered by tests.
- The labeller is a model, not a person. One independent human labeller would be stronger.
- Policy over text, not a sandbox: a command can be spelled in a way the patterns miss. Nothing
  here was tested live end to end with an agent and a UI; the approval prompt has no UI yet.
- The agent must still be run under OS limits (container, read-only mount) for the real guarantee.
