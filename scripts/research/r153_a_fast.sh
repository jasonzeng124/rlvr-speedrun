#!/bin/bash
# r153 (LOG 2026-11-30): track A update speed on the H200 with the same-maths speed options that need activation
# checkpointing off. r149 found checkpointing off alone about even (update 1.4 % faster per token by sums, 5.8 % slower
# by the median; 129 GB) but it is what compile_update and update_capture need, and those carry most of D's update
# speed. Arms: ctl (A 007's config as it is), fast (checkpointing off, compile_update, update_host_index,
# update_capture with D's widths 16/8/8, fast_puzzle_draw, prefetch_puzzle_draw, prefetch_encode, fast_reward) and
# fast_nocap (fast without update_capture, in case capture does not fit or fails with fp32 master weights).
# Timing only: Qwen3-1.7B-Base, seed 0, 40 timed updates per arm plus one profiled, the parts timer on.
# Read (set before the run): update seconds per 1,000 update tokens, sum over steps 5-40 divided by the tokens; an
# arm counts if it is at least 10 % below ctl and its gpu_mem_gb stays at or under 135 GB; also the median step time
# (t_part_step) over steps 5-40. Equivalence: step 1 samples the same completions in every arm, so step 1's loss and
# grad_norm must match ctl's within bf16 tolerance.
# Submit from slurm_logs inside `bash -lc`, e.g.
#   sbatch -p mit_normal_gpu --time=02:30:00 --gres=gpu:h200:1 -c 16 --mem=96G --exclude=node5100,node4301,node5102 \
#     -J rlvr-prep -o /home/zjason/rlvr-screens/slurm_logs/r153_%j.out /home/zjason/rlvr-screens/scripts/research/r153_a_fast.sh
# It runs from a frozen copy of the code (~/speed153) so the checkout can change while it waits; results go to the
# checkout.
cd /home/zjason/speed153 || exit 2
R=/home/zjason/rlvr-screens
C=records/v3/track_a/007_fp32_mal0_p96_cos583_s467_ent05_keepbest/config.json
M=Qwen/Qwen3-1.7B-Base
ok=/tmp/r153ok.$SLURM_JOB_ID
rm -f $ok
( stat /home/zjason/orcd/pool/vllm-venv/bin/activate >/dev/null && /home/zjason/orcd/pool/vllm-venv/bin/python -c pass \
  && touch $ok ) &
for i in $(seq 1 60); do [ -e $ok ] && break; sleep 5; done
[ -e $ok ] || { echo "=== pool venv unreadable in 300 s on $(hostname); exiting"; exit 3; }
rm -f $ok
echo "=== r153 on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date -u +%FT%TZ)"
lib=$(g++ -print-file-name=libstdc++.so.6)
[[ $lib == /* ]] && export LD_LIBRARY_PATH=$(dirname $lib)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
source /home/zjason/orcd/pool/vllm-venv/bin/activate
module load cuda/13.0.1
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$HOME/.cache/huggingface \
  HF_HUB_OFFLINE=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8
run() {
  local arm=$1; shift
  local O=$R/calibration/research_r153/$arm/seeds/0
  mkdir -p $O/run
  echo "=== r153 $arm $(date -u +%FT%TZ)"
  python scripts/research/profile_update.py --config $C --model $M --out $O/profile.json --warm 40 --steps 1 --parts \
    --out-dir $O/run --seed 0 "$@" > $O/stdout.log 2>&1
  echo "rc=$? $(tail -n 1 $O/stdout.log | cut -c1-160)"
}
run ctl
F="--set grad_checkpoint=false --set compile_update=true --set fast_puzzle_draw=true --set prefetch_puzzle_draw=true \
  --set prefetch_encode=true --set fast_reward=true"
run fast $F --set update_host_index=true --set update_capture=true --set update_capture_width_step=16 \
  --set update_capture_row_step=8 --set update_capture_group_step=8
run fast_nocap $F
echo "=== r153 done $(date -u +%FT%TZ)"
