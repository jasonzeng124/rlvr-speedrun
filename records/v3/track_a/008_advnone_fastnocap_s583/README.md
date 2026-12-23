# Track A 008: A 007 with mean-centred advantages, the full 583-step schedule and faster steps

This is a track A record on the H200 board. The mean test ladder score over all five seeds is
**0.4648 ± 0.0058**. Every seed finished within the 5-h budget.

`scripts/validate_record_v3.py` passes. Against the H200 holder, A 007 (0.4527 ± 0.0113), the
one-sided Welch test gives t = 2.15, df 6.0, p = 0.038. A 008 therefore replaces A 007 as the
track A holder, with a gain of +0.012.

## What ran

The recipe is A 007's, with three changes:

- **Mean-centred group advantages** (`adv_norm: "none"`, as in Dr. GRPO). Each row's advantage is
  its reward minus its group's mean reward. A 007 also divided by the group's standard deviation.
- **Training may run to step 583** (`max_steps` 583, the end of the cosine) instead of 467. The
  17,400-s time stop (`budget_steps_time_stop`) still ends a run early if the steps don't fit.
  Three seeds stopped on time, at steps 536, 542 and 556; the other two reached step 583. The
  learning rate follows training time (`lr_at` uses `train_s`), so a time stop still reaches the
  end of the cosine.
- **Speed options.** Gradient checkpointing is off and `compile_update` is on. Puzzles are drawn
  and prompts encoded on a background thread (`fast_puzzle_draw`, `prefetch_puzzle_draw`,
  `prefetch_encode`). The update's host-side index building is faster (`fast_reward`,
  `fast_plan_mask`). None of these options changes the maths: each computes the same tensors
  (see their comments in `rlvr_speedrun/grpo.py` and the LOG entries they cite). With them, A 008
  averaged 31.0 s of clock per step over 536-583 steps; A 007 averaged 32.7 s over 467.

It also logs analysis data that does not affect training: `layer_grad_every` 20, `sample_every`
20 with `sample_limit` 16, and `eval_answers`.

A 007's recipe, unchanged:

- Qwen3-1.7B-Base.
- Training puzzles come from the ladder-level generators. The dev and test ladders are excluded.
- Answers are constrained to well-formed expressions during rollouts.
- fp32 master weights. The learning rate is 1e-6, on a cosine down to 0.1x counted over 583 steps.
- 96 prompts per step, 8 samples per prompt. Zero-advantage rows are skipped.
- Truncated outputs get a training reward of 0.
- An entropy floor: coefficient 0.05 while entropy is below 0.1.
- `keep_best_dev`: the run evaluates on the dev ladder every 50 steps from step 50, and at the
  last step. It ends on the weights of its best in-loop dev eval. Those evals and the weight
  copies count against the clock. **This record chose its checkpoint by its own in-loop dev
  evals**, which RULES_v3 has allowed since v3.4 (2026-11-10). The test ladder is scored once, on
  the chosen weights.
- Sampler: `constrain: true`, T = 1, no think budget.
- No external data.

It was promoted from the research screen `calibration/research_r165/a007_advnone` (H200). That
screen is this config with `no_save`. Its kept dev evals were 0.425, 0.460, 0.488, 0.462 and
0.472, with mean 0.461. That is at least A 007's line of 0.459 (dev 0.429 + 0.03), and four of
the five seeds were above 0.429, with none collapsed. This meets the 5-seed promotion rule.

The seeds ran on 2026-12-22 on four mit_preemptable H200 SXM workers (`NVIDIA H200`) on MIT
Engaging. Each seed ran `scripts/research/run_item.sh`: first `scripts/warm_start.sh`, untimed,
then `scripts/run_seed_v3.sh` (training, then the test ladder). The software is this repository
at the commits listed in `docs/research/LOG.md`, with `uv.lock`'s package versions.

| seed | node | test ladder | pass@16 | mean tokens | truncated | kept step | kept in-loop dev | last in-loop dev | steps | total_s | within 18,000 s | warm start |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | node4300 | 0.4738 | 0.7221 | 680 | 0.50 | 542 | 0.483 | 0.483 | 542 | 17508 | yes | 45 s |
| 1 | node5200 | 0.4592 | 0.6779 | 687 | 0.50 | 583 | 0.440 | 0.440 | 583 | 17204 | yes | 63 s |
| 2 | node5001 | 0.4613 | 0.7321 | 696 | 0.48 | 550 | 0.480 | 0.445 | 556 | 17469 | yes | 21 s |
| 3 | node5001 | 0.4671 | 0.7063 | 672 | 0.50 | 583 | 0.457 | 0.457 | 583 | 17028 | yes | 26 s |
| 4 | node4300 | 0.4627 | 0.7104 | 685 | 0.51 | 536 | 0.460 | 0.460 | 536 | 17459 | yes | 7 s |

- The test ladder score over all five seeds is 0.4648 ± 0.0058. The kept in-loop dev mean is
  0.464.
- On the clock, the seeds took 283.8-291.8 min of the 300. A 007 took 247-264 min.
- By level, the mean pass@1 against A 007's is: L1 0.989 (+0.007), L2 0.561 (+0.010),
  L3 0.330 (-0.014), L4 0.268 (+0.028), L5 0.065 (+0.011) and L6 0.576 (+0.030). pass@16 (0.710
  against 0.708), mean tokens (684 against 682) and the truncated share (0.496 for both) are
  almost unchanged.
- `warm_start.log` lists every warm start.

## What the checkpoint choice did

Only seed 2 kept an earlier checkpoint than its last one: it kept step 550 (dev 0.480), against
0.445 at its time stop at step 556. The other four seeds kept their last step. The in-loop dev
eval is on 600 puzzles, so a gap of 0.01-0.03 between two evals is within its noise; seed 2's
0.035 is just above that.

## Preempted attempts

None. Every seed ran to the end on its first attempt.
