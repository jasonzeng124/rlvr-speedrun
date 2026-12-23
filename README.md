# RLVR Speedrun (Countdown)

A leaderboard for **reinforcement learning with verifiable rewards (RLVR)**, in the spirit of
[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt). Teach a language model to solve
Countdown puzzles (combine the given numbers with the allowed operators, each used once, to hit
a target) **as well as possible within a fixed GPU budget**. Training uses generated puzzles, a
deterministic verifier and, since 2026-10-19, any public dataset that isn't Countdown-specific:
no solutions, no other models.

**Benchmark v3** (current) scores each entry on a frozen **difficulty ladder**: 6 levels x 400
puzzles, from 4 numbers with `+ -` up to 6 numbers with all four operators. The score is the mean
per-level pass@1 over 16 samples per puzzle. The rules are in [docs/RULES_v3.md](docs/RULES_v3.md);
the evidence behind each choice is in [docs/v3_design.md](docs/v3_design.md).

## Tracks

| track | start from | budget (1x H200 SXM, since 2026-10-25) | data |
|---|---|---|---|
| **A** | `Qwen/Qwen3-1.7B-Base` (pinned revision) | 5 h of GPU wall clock | generated puzzles + verifier verdicts + public non-Countdown datasets |
| **D** (experimental) | random init, any architecture | 6 h **including pretraining** | any public non-Countdown dataset (baseline: FineWeb-Edu, pinned); RL as track A |

Track D is labelled experimental. In the H200 pilots, the best recipes reached about 0.15-0.17 on
the dev ladder, and nothing tried went past that: longer pretraining, Muon, a 335M model, more
exploration, a think budget. The first H100 records scored lower, about 0.12 on the test ladder,
and GPU speed doesn't explain the gap ([docs/RULES_v3.md](docs/RULES_v3.md), "Baselines"). The
models learn a few fixed answer templates and write no intermediate arithmetic. Breaking 0.20 is
the open challenge. Public datasets that aren't Countdown-specific (math text, worked solutions)
became allowed on 2026-10-19. Record 002 adds published arithmetic to pretraining and scores
0.151, but its models still write no intermediate arithmetic.

## Leaderboard (v3.1, H200)

Since 2026-10-25 the reference GPU is one **H200 SXM** (`NVIDIA H200`; RULES_v3, "Clock and
hardware"). The first H200 records are reruns of the H100 holders' configs; they are in progress.

### Track A (H200)

| # | record | test ladder score (mean ± sd) | N | sampler | clock (measured) | author |
|---|---|---:|--:|---|---|---|
| 008 | **[008_advnone_fastnocap_s583](records/v3/track_a/008_advnone_fastnocap_s583)** (holder) | **0.4648 ± 0.0058** | 5 | constrained | 284-292 min GRPO | Claude / @jasonzeng124 |
| 007 | [007_fp32_mal0_p96_cos583_s467_ent05_keepbest](records/v3/track_a/007_fp32_mal0_p96_cos583_s467_ent05_keepbest) | 0.4527 ± 0.0113 | 5 | constrained | 247-264 min GRPO | Claude / @jasonzeng124 |
| 006 | [006_fp32_mal0_cos500_s400_ent05_keepbest](records/v3/track_a/006_fp32_mal0_cos500_s400_ent05_keepbest) | 0.4123 ± 0.0127 | 5 | constrained | 139-160 min GRPO | Claude / @jasonzeng124 |
| 004 | [004_ladder_constrained_h200](records/v3/track_a/004_ladder_constrained_h200) | 0.2671 ± 0.0565 | 5 | constrained | 291-292 min GRPO | Claude / @jasonzeng124 |

008 is 007's recipe with mean-centred group advantages (no division by the group's standard
deviation), training allowed to the end of the 583-step cosine (the 17,400-s time stop ends three
seeds at steps 536-556), and speed options that keep the same maths. It beats 007 by +0.012
(one-sided Welch p = 0.038).

007 is 006's recipe with 96 prompts per step instead of 64, the cosine counted over 583 steps
and training stopped at step 467, so it uses about 250 of its 300 minutes. It beats 006 by +0.040
(one-sided Welch p = 0.0004).

006 is A 005's recipe (fp32 master weights at lr 1e-6 on a cosine, zero-advantage rows skipped,
truncated outputs rewarded 0, stopped at step 400) plus an entropy floor, and it ends on its best
in-loop dev checkpoint (RULES v3.4). It beats 004 by +0.145 (one-sided Welch p = 0.0019). A 005
(0.3400 ± 0.0815) did not clear the significance test against 004 and is not listed.

004 reruns A 001's config unchanged on the H200, after the untimed warm-up (v3.2). As on the H100,
one seed collapsed into single guesses and still scored 0.183 (see its README).

### Track D (H200)

| # | record | test ladder score (mean ± sd) | N | sampler | clock (measured) | author |
|---|---|---:|--:|---|---|---|
| 008 | **[008_native_fused46_lr12e-6](records/v3/track_d/008_native_fused46_lr12e-6)** (holder) | **0.3315 ± 0.0125** | 5 | constrained | 46 min pretraining + 300 min GRPO (346-347 min in all) | Claude / @jasonzeng124 |
| 007 | [007_dm_math_sil64c05_batched_muon56](records/v3/track_d/007_dm_math_sil64c05_batched_muon56) | 0.2644 ± 0.0076 | 5 | constrained | 56 min pretraining + 290 min GRPO (348 min in all) | Claude / @jasonzeng124 |
| 006 | [006_dm_math_fp32_shape05_lr6e-6_sil64c05](records/v3/track_d/006_dm_math_fp32_shape05_lr6e-6_sil64c05) | 0.2444 ± 0.0158 | 5 | constrained | 112 min pretraining + 234 min GRPO (348-349 min in all) | Claude / @jasonzeng124 |
| 005 | [005_dm_math_fp32_shape05_lr6e-6](records/v3/track_d/005_dm_math_fp32_shape05_lr6e-6) | 0.2150 ± 0.0287 | 5 | constrained | 112 min pretraining + 234 min GRPO (348-349 min in all) | Claude / @jasonzeng124 |
| 004 | [004_dm_math_fp32_h200_warm](records/v3/track_d/004_dm_math_fp32_h200_warm) | 0.1552 ± 0.0217 | 5 | constrained | 112 min pretraining + 234 min GRPO (347-350 min in all) | Claude / @jasonzeng124 |

008 is 007 with rollouts from the same-process (native) sampler instead of vLLM, an update that reuses the
sampler's work, 46 min of pretraining on the fused-loss path (about the tokens of 007's 56) with the 10 min
moved to RL, and the RL lr doubled to 1.2e-5. Its seeds ran 39,181 to 45,578 RL steps against 007's 16,318 to
19,735. It beats 007 by +0.067 (one-sided Welch p = 1.4e-5). The screens put most of the gain on the extra
steps and about +0.016 on the lr (see its README).

007 is 006 with pretraining by Muon for 56 min instead of AdamW for 112, the 56 min saved moved to RL, and the
constrained sampler's mask applied to the whole batch at once, which makes RL steps faster (16,318 to 19,735
steps a seed against 10,068 to 11,380). It beats 006 by +0.020 (one-sided Welch p = 0.023). Later screens put
most of the gain on the extra RL steps and little on the Muon split (see its README).

006 is 005 plus self-imitation: during RL, each step also replays up to 64 of the run's own verifier-correct
completions, kept with their original puzzles in a buffer that starts empty in every seed and is never carried
between runs (see its README). It beats 005 by +0.029 (one-sided Welch p = 0.045).

005 is 004 with RL at lr 6e-6 and partial credit 0.5 for well-formed wrong answers. It beats 004 by
+0.060 (one-sided Welch p = 0.0034).

004 reruns D 002's config unchanged on the H200, after the untimed warm-up (v3.2). The first H200
rerun, [003](records/v3/track_d/003_dm_math_fp32_h200), failed: two seeds ran over the 6-h budget.

## Leaderboard (v3.0, H100, closed 2026-10-24)

H100 80GB SXM records. They keep their scores and are not compared with H200 records.

### Track A

| # | record | test ladder score (mean ± sd) | N | sampler | clock (measured) | author |
|---|---|---:|--:|---|---|---|
| 000 | [000_baseline](records/v3/track_a/000_baseline) | 0.1295 ± 0.0098 | 5 | free | 291 min GRPO | @jasonzeng124 |
| 001 | **[001_ladder_constrained](records/v3/track_a/001_ladder_constrained)** (holder) | **0.2481 ± 0.0460** | 5 | constrained | 291-292 min GRPO | @jasonzeng124 |

001 beats 000 with one-sided Welch p = 0.0019. One of its seeds collapsed into ~40-token single
guesses and still scored 0.186, so its seed spread is ~5x the baseline's (see its README).

### Track D

| # | record | test ladder score (mean ± sd) | N | sampler | clock (measured) | author |
|---|---|---:|--:|---|---|---|
| 000 | [000_baseline](records/v3/track_d/000_baseline) | 0.1166 ± 0.0163 | 5 | constrained | 112 min pretraining + 236 min GRPO | @jasonzeng124 |
| 002 | **[002_dm_math_fp32](records/v3/track_d/002_dm_math_fp32)** (holder) | **0.1512 ± 0.0202** | 5 | constrained | 112 min pretraining + 236-237 min GRPO | Claude / @jasonzeng124 |

002 beats 000 with one-sided Welch p = 0.0092. It adds DeepMind mathematics_dataset arithmetic
(published question-answer pairs) to the pretraining tokens, and runs RL with fp32 master weights
(see its README).

Not records: [track D 001_muon_pretrain](records/v3/track_d/001_muon_pretrain) (0.1162 ± 0.0156,
p = 0.52 against 000; a negative result).

All samplers run at T = 1 with no think budget. "Constrained" is answer-constrained decoding:
inside `<answer>`, only well-formed expressions over the puzzle's numbers and operators can be
sampled. At scoring it adds about +0.011-0.014 to track A 000 and +0.016 to 001's healthy seeds
(001's README). A new record must beat the holder's mean with a one-sided Welch t-test
(p < 0.05) over >= 5 seeds.

## Quickstart

```bash
uv sync                      # CPU torch by default; tests run on CPU
uv run pytest -q

# on a GPU box (reference software: vllm 0.30.0, torch 2.13.0+cu130, transformers 5.17.0)
pip install "vllm==0.30.0" "transformers==5.17.0" pyarrow numpy accelerate huggingface_hub && pip install -e . --no-deps
python scripts/prepare_track_d_data.py            # track D only: pinned FineWeb-Edu shards + tokenizer (CPU, untimed)

# cheap development loop on any GPU (4 min runs, unranked; STAGE=train stops before the test ladder)
STAGE=train bash scripts/run_seed_v3.sh records/v3/smoke/track_d 0

# one seed of a new record end to end: (pretraining,) GRPO, clock.json, test-ladder score
mkdir -p records/v3/track_d/002_my_record && cp records/v3/track_d/000_baseline/config.json records/v3/track_d/002_my_record/
bash scripts/run_seed_v3.sh records/v3/track_d/002_my_record 0

# check a record before opening a PR
uv run python scripts/validate_record_v3.py records/v3/track_d/002_my_record --compare-to records/v3/track_d/000_baseline
```

A seed folder that already holds a run is never overwritten, so the committed records' seeds
can't be rerun in place.

Hosted GPUs: `scripts/modal_v3.py` runs a seed on a Modal H100 (it produced one complete track A
seed, `records/v3/track_a/000_baseline/extra/modal_0`). `scripts/aws/spot_launch.sh` (`V3=1`)
is meant to run seeds on self-terminating AWS instances, but it has only been smoke-tested on an
A10G, and its defaults (security group, key, AMI, record) are the maintainer's, so override them.
See [CONTRIBUTING.md](CONTRIBUTING.md) for how to submit a record.

## Layout

```
rlvr_speedrun/
  countdown.py       puzzle generator, prompt, verifier (part of the benchmark: do not change)
  ladder.py          the v3 difficulty ladder and its training stream
  ladder_confirm.py  the v3 scorer (test ladder, 16 samples, the record's sampler)
  constrained.py     answer-constrained decoding (logits processor + trainer renormalisation)
  vllm_constrained.py  the vLLM V1 adapter for it
  grpo.py            the GRPO trainer (vLLM rollouts); config fields are CLI flags
  benchmark.py       protocol constants and pins
scripts/
  run_seed_v3.sh             one v3 seed end to end
  prepare_track_d_data.py    pinned track D data (CPU)
  pretrain_scratch.py        track D baseline pretraining (Llama-style, AdamW or Muon)
  validate_record_v3.py      v3 record checks + holder test (CI runs validate_all_records.py)
  aws/, slurm/               unattended runs on AWS and on a Slurm cluster
data/ladder_v3_{dev,test}.jsonl   frozen ladders (tune on dev; test is for the final score only)
records/v3/track_{a,d}/<NNN>_<slug>/   one folder per record
calibration/                 pilot and sweep logs behind the design decisions
```

## Earlier versions (retired)

v1 and v2 raced **Qwen2.5-0.5B** to a pass-rate threshold on 4-number puzzles (v1: 10 %, v2: 20 %
with a separate confirmation set). Their rules are in [RULES.md](RULES.md), and the v2
calibration is in [docs/plateau_calibration.md](docs/plateau_calibration.md). v3 replaced them
because one threshold can't fit very different models, and a ladder shows where the gains come
from. The v1 leaderboard is kept as history.

Hardware: **one H100 80GB SXM**, all seeds of a record on one provider. Track A
base model: **Qwen/Qwen2.5-0.5B** (pretrained-only checkpoint, no
post-training). Threshold: **20% pass rate** (v2; v1: 10%) on the frozen 2,000-puzzle eval,
N >= 3 consecutive seeds (v2: 10); a new record holder must beat the old one at
`p < 0.05` (one-sided Welch t-test, see [RULES.md](RULES.md)).

#### v1 Track A — fixed base model, RL only

| # | record | time to 10% (mean ± std) | N | final pass rate | guardrail | vs previous | author |
|---|--------|-------------------------:|--:|----------------:|-----------|-------------|--------|
| 1 | [002_curriculum_qwen05b_h100](records/track_a/002_curriculum_qwen05b_h100) | 783 ± 216 s | 3 | 0.104 | not measured | first record | Devin / @jasonzeng124 |
| 2 | [003_nokl_deferred_eval_h100](records/track_a/003_nokl_deferred_eval_h100) | 573 ± 214 s | 3 | 0.105 | not measured | untested (pre-dates the rule) | Devin / @jasonzeng124 |
| 3 | [004_nokl_guardrail_h100](records/track_a/004_nokl_guardrail_h100) | 958 ± 348 s ¹ | 10 | 0.106 | pass (Δloss +0.001) | same recipe as 003 | Devin / @jasonzeng124 |
| 4 | **[005_prefix_kv_compile_h100](records/track_a/005_prefix_kv_compile_h100)** (holder) | **460 ± 196 s** ¹ | 10 | 0.108 | pass (Δloss +0.001) | beats 004, p = 0.0007 (p = 0.0007 on the 7 vs 7 RunPod seeds) | Devin / @jasonzeng124 |

¹ Mixed provider (seeds 0-2 Modal, 3-9 RunPod), grandfathered; 004's RunPod
seeds were significantly slower than its Modal seeds (1088 vs 655 s), see its
README. Ranked records now run all seeds on one provider.

Record 004 is the same recipe as 003 with the guardrail measured; 005 is the
same RL recipe on a 2x faster trainer (shared-prefix KV reuse, compiled
static-cache decode, full-softmax sampler). Both were first submitted with 3
seeds (004: 655 ± 116 s, 005: 511 ± 123 s — a difference that was *not*
significant, p = 0.11) and then extended to 10 seeds each to measure the real
variance: 004's first three seeds turned out to be lucky draws, and the
std of time-to-threshold is 200-350 s, i.e. 40 % of the mean. Reducing that
variance is itself a good record: per
[docs/threshold_calibration.md](docs/threshold_calibration.md) 97 % of it is
steps-to-threshold (learning speed), not host speed or eval noise. Negative
results (dynamic sampling, T=1.0, Dr. GRPO advantages) are written up in
record 005's README.

Not ranked: [000_smoke_cpu](records/track_a/000_smoke_cpu),
[001_smoke_gpu_qwen05b](records/track_a/001_smoke_gpu_qwen05b) (pipeline
smoke tests), and the RTX 4090 reproduction of record 002 in
[002_curriculum_qwen05b_h100/repro_4090](records/track_a/002_curriculum_qwen05b_h100/repro_4090).


## Credits

Extends the modded-nanogpt / nanochat lineage. Every accepted record lists its author in the
leaderboard.
