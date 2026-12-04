# Deep dive: is the train malformed rate an early predictor of final dev?

Question from the A 007 dive (`2026-12-04_a007.md`: late malformed vs test r = 0.79 at n = 5) and the r154 dive (seed 2 sits in a low-malformed regime from step 100 and plateaus about 0.015-0.03 lower). Here the check is done over every finished screen. The analysis script was run from the session scratchpad and is not committed. Pearson r throughout; p-values are naive (they ignore that seeds share a recipe).

## Data and how it was built

- Walked `calibration/research_r*/<arm>/seeds/<n>` plus `records/v3/track_a/*` and `track_d/*`. Per seed: `train_log.jsonl` (`malformed_rate`, `mean_reward`, `step`), `eval_log.jsonl` (first in-loop `pass_rate`), `result.json` `final_pass_rate` = dev, `confirm_v3.json` `ladder_score` = test (records only), recipe from the seed `config.json` (else the arm's). `malformed_reward` missing in a config means the default -0.1 (`grpo.py`: `None` = the verifier's -0.1).
- **Skipped: 582 seed dirs without `result.json`** (340 of them have a train_log, so unfinished or preempted). Also dropped: 8 finished seeds under 100 steps (r111 smokes, r112 width probes). **Analysed: 225 seeds in 67 runs (arms)**; test exists for 80 of them (records only: 35 seeds / 7 runs on A, 45 seeds / 9 runs on D).
- Track by config: A = `model` is `Qwen/Qwen3-1.7B-Base` (53 seeds, 14 runs, all vllm, max_new_tokens 1024). D = everything else, i.e. a small pretrained model (172 seeds, 53 runs, max_new_tokens 256), split by `rollout_backend`: native (85 seeds, 30 runs) and vllm (87 seeds, 23 runs). Recipes inside one group still differ a lot (A: lr 1e-6 to 4e-6, 64 vs 96 prompts; D: lr 3e-6 to 3e-5, prompts 16-128, steps 300 to 63,559).
- Windows: m50 = mean train `malformed_rate` over steps 1-50, m100 = steps 51-100, mf20 / ml20 = first / last 20 % of the logged steps (rows of the log), r50 and rf20 the same for `mean_reward`, e0 = first in-loop dev eval (step 50 on A; median step 500 on D), mdrop = mf20 - ml20. On A the 20 % windows are about 93 steps (467-step runs); on D they span 1,600-12,000 steps.
- Group summaries (means over seeds):

| group | seeds / runs | steps (min / med / max) | dev | m50 | m100 | mf20 | ml20 | e0 |
|---|---|---|---|---|---|---|---|---|
| A, malformed_reward 0 | 33 / 10 | 400 / 467 / 531 | 0.405 | 0.51 | 0.18 | 0.37 | 0.35 | 0.038 |
| A, default -0.1 | 20 / 4 | 921 / 1131 / 9020 | 0.222 | 0.32 | 0.09 | 0.10 | 0.01 | 0.040 |
| D native | 85 / 30 | 300 / 38,045 / 63,559 | 0.283 | 0.13 | 0.00 | 0.00 | 0.00 | 0.098 |
| D vllm | 87 / 23 | 8,118 / 13,060 / 20,032 | 0.202 | 0.16 | 0.00 | 0.00 | 0.00 | 0.081 |

On D the malformed rate is already near 0 after step 100 (median m100 0.0013 native, 0.0019 vllm), so only m50 carries information there. On A with -0.1 it also goes to about 0; with malformed_reward 0 it stays at 0.2-0.5 all run.

## Results

### Across runs (seed level / run-mean level, dev as target)

| group | n seeds / runs | m50 | mf20 | ml20 | r50 | e0 | mf20 given rf20 (partial) |
|---|---|---|---|---|---|---|---|
| A mal 0 | 33 / 10 | -0.63 / -0.64 | -0.68 / -0.75 | +0.15 / -0.28 | +0.63 / +0.67 | +0.38 / +0.33 | -0.54 / -0.61 |
| A default | 20 / 4 | -0.73 / -0.99 | -0.68 / -0.99 | -0.62 / -0.98 | +0.72 / +0.98 | +0.70 / +0.93 | -0.64 / nan |
| D native | 85 / 30 | -0.13 / -0.03 | -0.77 / -0.90 | -0.12 / -0.33 | -0.01 / -0.03 | +0.09 / +0.06 | -0.52 / -0.72 |
| D vllm | 87 / 23 | -0.03 / 0.00 | -0.09 / -0.07 | -0.09 / -0.20 | +0.78 / +0.83 | +0.39 / +0.64 | +0.27 / +0.41 |

Readings:
- On A with malformed_reward 0 (the holder recipe family) early malformed (m50, mf20) is negatively correlated with final dev, about as strongly as early reward is positively correlated. Controlling for early reward leaves mf20 at -0.54 (n = 33) but -0.61 at n = 10 runs, p about 0.06. With only 10 runs and one shared recipe per run this is weak.
- The A default and D native "-0.99 / -0.90 / -0.77" cells are recipe contrasts, not seed signal. For A default there are 4 runs (R:000 baseline vs the later lr 1e-6 to 4e-6 runs; the baseline has m50 0.60 and dev 0.129). For D native, mf20 is nearly 0 everywhere (median 0.001) and tracks run length: corr(log steps, mf20) = -0.54 and corr(log steps, dev) = +0.67, so it measures "longer run" rather than early malformed. On D vllm, where run length does not drive dev (corr 0.11), mf20 vs dev is -0.09.
- Early reward and e0 are the stronger baselines where they carry signal (D vllm: r50 0.78, e0 0.39; A: r50 0.63-0.72). On D native r50 and e0 give nothing across runs (-0.01, 0.09) while a reward later in the first 20 % does (rf20 0.73).
- Partial correlations flip sign across groups (A pooled seeds: m50 given r50 = +0.61; D vllm +0.50; A mal 0: -0.23). That inconsistency is what recipe confounding looks like (lr and malformed_reward change both quantities), so none of the cross-run numbers should be read as seed-level or causal.
- Test as target (records only): A default 20 seeds m50 -0.74; A mal 0 15 seeds m50 -0.78, ml20 +0.58; D vllm 40 seeds m50 -0.05, ml20 -0.01. Across recipes dev and test agree (r 0.99 on A, n = 35; 0.98 on D, n = 45), so dev is a fair stand-in.

### Within a run, across seeds (arm mean removed; seeds of one run share a recipe)

This is the cleanest view of "does a seed's malformed rate foretell its score", answering the a007 question with more seeds. Only arms with at least 3 seeds are used; mean within-run dev sd is 0.036 on A and 0.015 on D (one 600-puzzle dev eval has SE about 0.02, so much of the within-run spread is eval noise).

| group | n seeds / runs | m50 | m100 | mf20 | ml20 | mdrop | r50 | e0 | rlast20 |
|---|---|---|---|---|---|---|---|---|---|
| A all | 47 / 10 | -0.31 | +0.09 | -0.04 | +0.34 | -0.33 | +0.18 | +0.40 | +0.92 |
| A mal 0 | 27 / 6 | -0.45 | +0.14 | -0.36 | +0.52 | -0.57 | +0.43 | +0.50 | +0.89 |
| A default | 20 / 4 | -0.20 | -0.03 | +0.39 | +0.35 | +0.37 | -0.08 | +0.32 | +0.94 |
| D all | 150 / 36 | 0.00 | -0.14 | -0.02 | +0.08 | -0.03 | +0.07 | +0.10 | +0.83 |
| D native | 68 / 17 | -0.01 | -0.18 | -0.02 | +0.13 | -0.11 | +0.05 | +0.41 | +0.86 |
| D vllm | 82 / 19 | 0.00 | -0.10 | -0.02 | 0.00 | -0.02 | +0.08 | -0.13 | +0.80 |

- **Track D: nothing.** All malformed windows are within +/-0.18 of 0 within a run, including n = 150 seeds. Within-run test (records, n = 45 seeds / 9 runs): ml20 -0.14, mf20 +0.03.
- **Track A, malformed_reward 0: weak, consistent with the 007 hint.** Seeds with higher malformed early (m50) end lower (-0.45, n = 27, p 0.02; about as strong as e0 +0.50 and r50 +0.43) and seeds with higher late malformed end higher (ml20 +0.52, p 0.01). Equivalently, seeds whose malformed rate falls more (mdrop) score lower, -0.57 (p 0.002). But late malformed is largely a read-out of late reward: controlling for rlast20 the ml20 correlation falls to +0.22 (p 0.27, n = 27); mdrop given rlast20 is -0.32 (p 0.10), and given r50 plus e0 it is -0.38 (p 0.05). Pooling all of A within-run: ml20 +0.40 against test (n = 35 seeds, 7 runs), but ml20 given rlast20 only +0.12 (p 0.42, n = 47).
- **Beyond early reward or early dev?** On D, no (malformed windows are 0, the baselines are weak too). On A mal 0, m50 is about as predictive as r50 and e0 and correlated with them. The late-window numbers given r50 + e0 are ml20 +0.35 (p 0.08) and mdrop -0.38 (p 0.05), n = 27, 6 runs. So at best a small addition, on one recipe family.

## What might be costing score, and how to test it

The holder seeds show it directly (A 007 seeds 0-4, last in-loop dev eval at step 467; conditional pass = pass_rate / (1 - malformed_rate)):

| seed | dev pass | dev malformed | conditional pass on finished answers |
|---|---|---|---|
| 0 | 0.432 | 0.515 | 0.89 |
| 1 | 0.402 | 0.210 | 0.51 |
| 2 | 0.412 | 0.528 | 0.87 |
| 3 | 0.427 | 0.558 | 0.97 |
| 4 | 0.413 | 0.178 | 0.50 |

- Two regimes reach the same dev: about half the samples malformed (truncated or unparseable) but nearly always right when they finish (0.87-0.97), or about 20 % malformed and only 50 % right when finished. The low-malformed regime is the policy committing to an answer earlier and guessing, and it ends about 0.01-0.03 lower on dev (and test: seeds 1 and 4 are the two lowest in a007). The high-malformed regime leaves roughly half the samples at zero reward; if those are length truncation at 1024 tokens, the ceiling is partly a token cap, not accuracy.
- With the default -0.1, malformed goes to about 0 and dev is much lower (0.222 for 4 runs vs 0.405 for malformed_reward 0), though lr, steps and prompts differ, so that is a hint only.
- I did not verify that train `malformed_rate`, dev `malformed_rate` and the test `truncated` field measure the same thing (a007 noted test `truncated` is about 0.50 for all five seeds). Step 1 of the test below settles it.

Concrete tests (each a screen or logging change, none run here):
1. **Log the split.** Add per sample `n_tokens`, `hit_max_new_tokens` and `answer_present` to the train and eval logs, so malformed = truncated + finished-but-unparseable. Then check on the existing holder checkpoints whether the 0.5 malformed seeds are mostly truncated at 1024.
2. **Length-cap screen.** Holder recipe (A 007), 3 seeds, max_new_tokens 1536 or 2048 for both train and eval (and the eval prompt budget), against the 5 holder seeds. If the truncation ceiling matters, dev should rise and malformed should fall without conditional pass dropping. Compare conditional pass, not only pass.
3. **Malformed-incentive screen at the same lr and length.** Holder recipe with malformed_reward -0.05 and with `malformed_reward_until` (e.g. -0.1 after step 200 on top of the 0 start, the existing option), 3 seeds each. This isolates the "learns to guess" regime that the default -0.1 and seeds 1 and 4 may show, with lr, steps and batch fixed (the cross-run contrast above is confounded).
4. **Selection check.** Early malformed predicts little beyond reward, so use no malformed-based early stopping or seed filtering; if a predictor is wanted, regress final dev on r50 and e0 per recipe (A: e0 at step 50 within-run +0.50, n = 27, 6 runs).
