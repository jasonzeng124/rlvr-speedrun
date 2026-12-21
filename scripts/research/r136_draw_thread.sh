#!/bin/bash
# r136 (LOG 2026-11-25 22:40): is the draw thread worth it once the draw is fast? r134 (fast_puzzle_draw plus
# prefetch_puzzle_draw) cut t_part_draw from 77 ms to 0.1 ms, but t_part_s_encode rose from 8 to 31 ms (the thread
# holds the GIL while the step tokenizes). This runs r134's setup on one B200 with two arms on the same node,
# fast_only (prefetch off) and fast_prefetch, 300 timed updates each. Both leave training the same (identical-puzzles
# tests), so the read is only the wall step: the median of the wall_s step over steps 100-299, arm against arm.
# Submit from slurm_logs inside `bash -lc`, e.g.
#   sbatch -p mit_preemptable --time=01:00:00 --gres=gpu:b200:1 -c 16 --mem=96G \
#     --exclude=node5500-c1,node5800-c1,node5702-c1 -J rlvr-prep \
#     -o /home/zjason/rlvr-screens/slurm_logs/r136_%j.out scripts/research/r136_draw_thread.sh
cd /home/zjason/rlvr-screens || exit 2
W=/home/zjason/orcd/pool/rlvr-ckpts/calibration/research_r93/d007s0_final/seeds/0/pretrained
ok=/tmp/r136ok.$SLURM_JOB_ID
rm -f $ok
( stat /home/zjason/orcd/pool/vllm-venv/bin/activate >/dev/null && /home/zjason/orcd/pool/vllm-venv/bin/python -c pass \
  && stat $W/model.safetensors >/dev/null && touch $ok ) &
for i in $(seq 1 60); do [ -e $ok ] && break; sleep 5; done
[ -e $ok ] || { echo "=== pool venv or weights unreadable in 300 s on $(hostname); exiting"; exit 3; }
rm -f $ok
echo "=== r136 on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date -u +%FT%TZ)"
lib=$(g++ -print-file-name=libstdc++.so.6)
[[ $lib == /* ]] && export LD_LIBRARY_PATH=$(dirname $lib)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
source /home/zjason/orcd/pool/vllm-venv/bin/activate
module load cuda/13.0.1
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$HOME/.cache/huggingface \
  HF_HUB_OFFLINE=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8
for arm in fast_only fast_prefetch; do
  pf=false; [ $arm = fast_prefetch ] && pf=true
  O=calibration/research_r136/${arm}/seeds/0
  mkdir -p $O/run
  echo "=== r136 $arm $(date -u +%FT%TZ)"
  python scripts/research/profile_update.py --config calibration/research_r106/final_native_ctl/config.json --model $W \
    --out $O/profile.json --warm 300 --steps 2 --parts --out-dir $O/run --set max_steps=1000000 \
    --set update_host_index=true --set update_capture=true --set update_capture_width_step=16 \
    --set update_capture_row_step=8 --set update_capture_group_step=8 --set grammar_fast_path=false --set fast_puzzle_draw=true --set prefetch_puzzle_draw=$pf > $O/stdout.log 2>&1
  echo "rc=$? $(tail -n 1 $O/stdout.log | cut -c1-160)"
done
echo "=== r136 done $(date -u +%FT%TZ)"
