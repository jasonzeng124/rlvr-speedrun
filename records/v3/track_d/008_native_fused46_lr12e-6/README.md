# Track D 008: D 007 with the native sampler, fused pretraining for 46 min and lr 1.2e-5

D 007's recipe (`records/v3/track_d/007_dm_math_sil64c05_batched_muon56`) with a faster RL step and a higher RL
learning rate: rollouts come from the **same-process (native) sampler** instead of vLLM, the update reuses the
sampler's work (`reuse_sampler_allowed`, `share_group_prompt`), pretraining runs **Muon on the fused-loss path
for 46 min** instead of 56, the 10 min saved go to RL (290 -> 300 min), and the RL lr is **1.2e-5** instead of
6e-6. Mean test ladder score of all five seeds: **0.3315 ± 0.0125**, against D 007's 0.2644 ± 0.0076. Every seed
finished within the 6-h budget.

`scripts/validate_record_v3.py` passes. Against the holder, D 007 (0.2644 ± 0.0076), the one-sided Welch test
gives t = 10.24, df 6.6, p = 1.4e-5, so D 008 replaces D 007 as the track D holder. The gain is +0.067.

## What ran

`config.json` is the gating screen's config (`calibration/research_r120/d007_speed_lr12e-6_h200`) without
`no_save`. Against D 007's config:

- `rollout_backend: "native"` (vLLM before): rollouts are sampled in the training process from the policy's own
  weights, with the same answer-constrained decoding at T = 1 (`rlvr_speedrun/grpo.py`, off by default).
  `constrain_batched` is off because it belongs to the vLLM path (the native sampler masks the whole batch).
- `reuse_sampler_allowed: true`: the update takes the allowed-token sets the sampler already computed instead of
  computing them again (bit-identical over 300 steps, `docs/research/LOG.md` 2026-11-18 12:03).
- `share_group_prompt: true`: the update runs each distinct prompt once and indexes its KV cache out to its
  group's rows instead of running it once per row (exact, fewer token positions).
- `micro_batch_tokens`: 32,768 -> 65,536.
- `lr`: 6e-6 -> 1.2e-5.
- `v3.pretrain.args` adds `--fused-loss` and uses `--micro-batch 128` (32 before); `v3.pretrain.minutes` goes
  from 56 to 46. The fused loss path is in `scripts/pretrain_scratch.py`. On seed 0 it reached 1.303 B tokens
  (val loss 2.901) in 46 min, where D 007's seed 0 reached 1.331 B (2.887) in 56.
- `time_budget_s`: 17,400 -> 18,000 (the RL phase, 290 -> 300 min). Pretraining plus RL is 20,760 s, as in D 007.
- `description`.

Everything else is D 007 (and so D 006):

- Pretraining from scratch on the pinned FineWeb-Edu shards, plus published DeepMind mathematics_dataset
  arithmetic (question-answer pairs, as published). See D 002's README for every external dataset with its
  revision.
- Muon pretraining at lr 4e-3; fp32 GRPO at constant lr with partial credit 0.5 (`shaping`), with
  zero-advantage rows skipped.
- Self-imitation as in D 006 and D 007 (`sil_rows: 64`, `sil_coef: 0.5`, `sil_buffer: 4096`,
  `sil_by_level: true`), under the limits that D 006's README lists: only this run's own verifier-accepted
  completions, a buffer in memory that starts empty with every seed, nothing relabelled.
- Sampler: `constrain: true`, T = 1, no think budget.

The gating screen was r120: this config with `no_save`, run end to end on the H200 in the 3-seed form. Its
in-loop final dev scores were 0.3100 / 0.3017 / 0.3217, each at or above D's line 0.281 (D 007's dev mean 0.251
+ 0.03) (`docs/research/LOG.md`, 2026-11-22 11:06 and 16:28). The config was committed (7fb0ef3) before any seed
ran.

Seeds ran from 2026-11-22 to 2026-11-26 on mit_preemptable H200 SXM workers (`NVIDIA H200`) on MIT Engaging.
Each seed ran `scripts/research/run_item.sh`: first `scripts/warm_start.sh`, untimed, then
`STAGE=all scripts/run_seed_v3.sh`. The software is this repository at the commits listed in
`docs/research/LOG.md`, with `uv.lock`'s package versions. No code differs from the repository. Seeds 1 and 3
finished three days after the others, on later commits: the commits in between add options that are off by
default (`fast_puzzle_draw`, `prefetch_puzzle_draw`, `grammar_fast_path`, update capture, `prefetch_encode`), and
this config sets none of them.

| seed | start (UTC) | node | test ladder | pass@16 | in-loop final dev | RL steps | pretrain_s | total_s | within 21,600 s | warm start |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2026-11-22 21:38 | node4803 | 0.3188 | 0.3746 | 0.295 | 45,578 | 2770 | 20790 | yes | 7 s |
| 1 | 2026-11-25 19:08 | node4803 | 0.3383 | 0.4092 | 0.310 | 41,037 | 2775 | 20795 | yes | 46 s |
| 2 | 2026-11-23 07:07 | node4602 | 0.3176 | 0.3717 | 0.308 | 41,161 | 2770 | 20791 | yes | 7 s |
| 3 | 2026-11-26 01:00 | node4803 | 0.3456 | 0.4154 | 0.320 | 42,701 | 2771 | 20794 | yes | 14 s |
| 4 | 2026-11-23 03:28 | node4803 | 0.3371 | 0.4092 | 0.323 | 39,181 | 2771 | 20792 | yes | 7 s |

- Test ladder score, mean of all five seeds: 0.3315 ± 0.0125 (D 007: 0.2644 ± 0.0076). Paired by seed with
  D 007 the differences are +0.0582 / +0.0845 / +0.0530 / +0.0730 / +0.0667. The in-loop final dev mean is
  0.311, and the mean pass@16 is 0.3960.
- On the clock, the seeds took 346.5-346.6 min of the 360.
- `warm_start.log` lists every warm start, one line for each attempt.
- No seed was dropped. Seeds 1, 2 and 3 were preempted and reran (next section).

## Preempted attempts

Slurm preempted nine attempts on the preemptable H200 partition: seed 1 four times, seed 2 once, seed 3 four
times. Each partial run's logs are in `extra/interrupted_<seed>_<attempt>`, with a `note.txt` giving its start,
node and how far it got. Two attempts (1_3, 3_3) were stopped about 4 min into pretraining, so only their
`stdout.log` exists. As RULES_v3 allows, each preemption reran the same seed from scratch, and each seed counts
once, with its complete run. None of the partial runs reached the final eval or the test ladder.

| attempt | start (UTC) | node | stopped at |
|---|---|---|---|
| 1_1 | 2026-11-22 23:21 | node4802 | RL step 41,768 (17,912 s of 18,000) |
| 1_2 | 2026-11-23 09:33 | node4602 | RL step 31,608 (13,227 s) |
| 1_3 | 2026-11-23 14:12 | node4601 | pretraining, about 4 min in |
| 1_4 | 2026-11-24 10:35 | node4802 | RL step 2,599 (1,529 s) |
| 2_1 | 2026-11-23 02:52 | node4602 | RL step 9,984 (5,004 s) |
| 3_1 | 2026-11-23 02:58 | node4602 | RL step 10,493 (4,705 s) |
| 3_2 | 2026-11-23 09:12 | node4802 | RL step 35,230 (14,550 s) |
| 3_3 | 2026-11-23 14:12 | node4601 | pretraining, about 4 min in |
| 3_4 | 2026-11-24 10:52 | node4800 | RL step 24,800 (13,053 s) |

## Where the gain comes from

The record is the test ladder comparison above. The screens around it (`docs/research/LOG.md`) say most of the
gain is RL steps, and a smaller part the lr:

- Steps. D 008's seeds ran 39,181 to 45,578 RL steps against D 007's 16,318 to 19,735 (about 2.3x, in an RL phase
  3 % longer). r98 timed the native sampler at 2.2x vLLM per generate call and 1.4-1.6x per RL step (2026-11-18
  03:00 and 04:18); `reuse_sampler_allowed` cut the update by 14.5 % (12:03).
- r101 (B200, RL only, D 007's pretrained weights): the native sampler against vLLM at D 007's settings ended
  +0.05 on dev in both pairs, a gain the LOG puts on the extra steps (2026-11-19 02:05 and 14:35).
- r102, the H200 gate for the native stack at D 007's lr 6e-6, ended its five seeds at a dev mean of 0.2943
  (2026-11-22 21:41), against D 007's in-loop 0.251.
- The lr. r105 (B200, RL only) put lr 1.2e-5 against 6e-6 on the native stack: +0.016 on dev at matched steps over
  three pairs (-0.005, +0.024, +0.029; 2026-11-21 17:13). On the H200, r120's seeds 0-2 averaged 0.3111 against
  r102's 0.2933 on the same seeds.
- The fused, 46-min pretraining reaches about the same tokens and validation loss as D 007's 56 min (above); it
  buys 10 min of RL, which was not screened on its own.
