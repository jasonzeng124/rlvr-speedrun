#!/bin/bash
# r147 (LOG 2026-11-27): where the host time left in an all-on step goes (INBOX ecb6a0f, "try harder" on speed).
# Timing only. The parts timer now splits replay_batch into rb_draw, rb_encode, rb_fill and rb_allowed, moves
# answer_open_mask to its own part (answer_open), and splits setup into setup (token counts, capture binding) and
# setup_plan (_plan_update). r136's profile setup on one B200 with the new-config options on, as a B200 config has
# them (update_capture with compile_update), 300 timed updates, seeds 0 and 1. The read is the median of each part
# over steps 100-299; it picks what moves off the critical path next.
# Submit from slurm_logs inside `bash -lc`, e.g.
#   sbatch -p mit_preemptable --time=01:00:00 --gres=gpu:b200:1 -c 16 --mem=96G \
#     --exclude=node5500-c1,node5800-c1,node5702-c1 -J rlvr-prep \
#     -o /home/zjason/rlvr-screens/slurm_logs/r147_%j.out /home/zjason/rlvr-screens/scripts/research/r147_parts.sh
cd /home/zjason/rlvr-screens || exit 2
W=/home/zjason/orcd/pool/rlvr-ckpts/calibration/research_r93/d007s0_final/seeds/0/pretrained
C=calibration/research_r106/final_native_ctl/config.json
ok=/tmp/r147ok.$SLURM_JOB_ID
rm -f $ok
( stat /home/zjason/orcd/pool/vllm-venv/bin/activate >/dev/null && /home/zjason/orcd/pool/vllm-venv/bin/python -c pass \
  && stat $W/model.safetensors >/dev/null && touch $ok ) &
for i in $(seq 1 60); do [ -e $ok ] && break; sleep 5; done
[ -e $ok ] || { echo "=== pool venv or weights unreadable in 300 s on $(hostname); exiting"; exit 3; }
rm -f $ok
echo "=== r147 on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date -u +%FT%TZ)"
lib=$(g++ -print-file-name=libstdc++.so.6)
[[ $lib == /* ]] && export LD_LIBRARY_PATH=$(dirname $lib)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
source /home/zjason/orcd/pool/vllm-venv/bin/activate
module load cuda/13.0.1
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$HOME/.cache/huggingface \
  HF_HUB_OFFLINE=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8
for seed in 0 1; do
  O=calibration/research_r147/all_on/seeds/$seed
  mkdir -p $O/run
  echo "=== r147 all_on seed $seed $(date -u +%FT%TZ)"
  python scripts/research/profile_update.py --config $C --model $W --out $O/profile.json --warm 300 --steps 2 --parts \
    --out-dir $O/run --seed $seed --set max_steps=1000000 --set update_host_index=true --set update_capture=true \
    --set update_capture_width_step=16 --set update_capture_row_step=8 --set update_capture_group_step=8 \
    --set grammar_fast_path=true --set fast_puzzle_draw=true --set prefetch_puzzle_draw=true --set prefetch_encode=true \
    --set compile_update=true > $O/stdout.log 2>&1
  echo "rc=$? $(tail -n 1 $O/stdout.log | cut -c1-160)"
done
echo "=== r147 done $(date -u +%FT%TZ)"
