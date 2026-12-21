#!/bin/bash
# r155 (LOG 2026-12-01): does the B200 step grow with the batch? (INBOX ac662ae and acbc84b, speed headroom.)
# Timing only: r152's setup (r147's profile on D 007's weights, one B200, all new-config speed options on), seed 0,
# 300 timed updates per arm, prompts_per_step 64 / 128 / 256 at the current micro_batch_tokens (65536), plus 256 with
# micro_batch_tokens 262144 (the same number of micro-batches as 64). The code is the frozen copy in ~/speed155.
# The read is the median step, generate and update over steps 100-299, and the time per prompt against 64.
# Submit from slurm_logs inside `bash -lc`, e.g.
#   sbatch -p mit_preemptable --time=02:30:00 --gres=gpu:b200:1 -c 16 --mem=96G \
#     --exclude=node5500-c1,node5800-c1,node5702-c1 -J rlvr-prep \
#     -o /home/zjason/rlvr-screens/slurm_logs/r155_%j.out /home/zjason/rlvr-screens/scripts/research/r155_batch.sh
cd /home/zjason/speed155 || exit 2
W=/home/zjason/orcd/pool/rlvr-ckpts/calibration/research_r93/d007s0_final/seeds/0/pretrained
C=/home/zjason/rlvr-screens/calibration/research_r106/final_native_ctl/config.json
R=/home/zjason/rlvr-screens/calibration/research_r155
ok=/tmp/r155ok.$SLURM_JOB_ID
rm -f $ok
( stat /home/zjason/orcd/pool/vllm-venv/bin/activate >/dev/null && /home/zjason/orcd/pool/vllm-venv/bin/python -c pass \
  && stat $W/model.safetensors >/dev/null && touch $ok ) &
for i in $(seq 1 60); do [ -e $ok ] && break; sleep 5; done
[ -e $ok ] || { echo "=== pool venv or weights unreadable in 300 s on $(hostname); exiting"; exit 3; }
rm -f $ok
echo "=== r155 on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date -u +%FT%TZ)"
lib=$(g++ -print-file-name=libstdc++.so.6)
[[ $lib == /* ]] && export LD_LIBRARY_PATH=$(dirname $lib)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
source /home/zjason/orcd/pool/vllm-venv/bin/activate
module load cuda/13.0.1
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$HOME/.cache/huggingface \
  HF_HUB_OFFLINE=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8
python -c "import rlvr_speedrun.grpo as g; assert '/speed155/rlvr_speedrun/' in g.__file__, g.__file__; assert hasattr(g.GRPOConfig, 'replay_keeps_prompt')" || exit 4
seed=0
for arm in p64 p128 p256 p256_mbt4x; do
  case $arm in
    p64) pps=64; mbt=65536 ;;
    p128) pps=128; mbt=65536 ;;
    p256) pps=256; mbt=65536 ;;
    p256_mbt4x) pps=256; mbt=262144 ;;
  esac
  O=$R/$arm/seeds/$seed
  mkdir -p $O/run
  echo "=== r155 $arm seed $seed $(date -u +%FT%TZ)"
  python scripts/research/profile_update.py --config $C --model $W --out $O/profile.json --warm 300 --steps 2 --parts \
    --out-dir $O/run --seed $seed --set max_steps=1000000 --set update_host_index=true --set update_capture=true \
    --set update_capture_width_step=16 --set update_capture_row_step=8 --set update_capture_group_step=8 \
    --set grammar_fast_path=true --set fast_puzzle_draw=true --set prefetch_puzzle_draw=true --set prefetch_encode=true \
    --set compile_update=true --set fast_reward=true \
    --set fast_plan_mask=true --set replay_keeps_allowed=true --set replay_keeps_prompt=true \
    --set prompts_per_step=$pps --set micro_batch_tokens=$mbt > $O/stdout.log 2>&1
  echo "rc=$? $(tail -n 1 $O/stdout.log | cut -c1-160)"
done
echo "=== r155 done $(date -u +%FT%TZ)"
