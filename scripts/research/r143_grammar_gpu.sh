#!/bin/bash
# r143 (LOG 2026-11-26): grammar_gpu, the answer grammar as device tables in the native sampler (gpu_grammar.py).
# First the equivalence check on the GPU (check_grammar_gpu.py: 12 sampled calls of a training step's 512 rows and one
# greedy dev call; sequences, finish points and per-position allowed sets must equal the host grammar's, CUDA graphs
# on). Then r136's profile setup, 300 timed updates per arm on one B200, arms in the order off, on, on, off (seeds 0
# and 1 of each), with the new-config options on (fast_puzzle_draw, prefetch_puzzle_draw, prefetch_encode,
# grammar_fast_path, compile_update) and update_capture off; the read is the median wall step over steps 100-299 and
# t_part_s_generate / s_mask_cpu, arm against arm. The profile arms run only if the check passes.
# Submit from slurm_logs inside `bash -lc`, e.g.
#   sbatch -p mit_preemptable --time=01:30:00 --gres=gpu:b200:1 -c 16 --mem=96G \
#     --exclude=node5500-c1,node5800-c1,node5702-c1 -J rlvr-prep \
#     -o /home/zjason/rlvr-screens/slurm_logs/r143_%j.out /home/zjason/rlvr-screens/scripts/research/r143_grammar_gpu.sh
cd /home/zjason/rlvr-screens || exit 2
W=/home/zjason/orcd/pool/rlvr-ckpts/calibration/research_r93/d007s0_final/seeds/0/pretrained
C=calibration/research_r106/final_native_ctl/config.json
ok=/tmp/r143ok.$SLURM_JOB_ID
rm -f $ok
( stat /home/zjason/orcd/pool/vllm-venv/bin/activate >/dev/null && /home/zjason/orcd/pool/vllm-venv/bin/python -c pass \
  && stat $W/model.safetensors >/dev/null && touch $ok ) &
for i in $(seq 1 60); do [ -e $ok ] && break; sleep 5; done
[ -e $ok ] || { echo "=== pool venv or weights unreadable in 300 s on $(hostname); exiting"; exit 3; }
rm -f $ok
echo "=== r143 on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date -u +%FT%TZ)"
lib=$(g++ -print-file-name=libstdc++.so.6)
[[ $lib == /* ]] && export LD_LIBRARY_PATH=$(dirname $lib)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
source /home/zjason/orcd/pool/vllm-venv/bin/activate
module load cuda/13.0.1
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$HOME/.cache/huggingface \
  HF_HUB_OFFLINE=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8
O=calibration/research_r143/check
mkdir -p $O
echo "=== r143 check $(date -u +%FT%TZ)"
python scripts/research/check_grammar_gpu.py --config $C --model $W --out $O/check.json --sampled 12 --greedy 1 --greedy-size 500 \
  --set grammar_fast_path=true > $O/stdout.log 2>&1
rc=$?
echo "rc=$rc $(tail -n 12 $O/stdout.log | tr '\n' ' ' | cut -c1-400)"
[ $rc = 0 ] || { echo "=== r143 check failed; no profile arms"; exit 4; }
for pair in "gg_off 0 false" "gg_on 0 true" "gg_on 1 true" "gg_off 1 false"; do
  set -- $pair
  O=calibration/research_r143/$1/seeds/$2
  mkdir -p $O/run
  echo "=== r143 $1 seed $2 $(date -u +%FT%TZ)"
  python scripts/research/profile_update.py --config $C --model $W --out $O/profile.json --warm 300 --steps 2 --parts \
    --out-dir $O/run --seed $2 --set max_steps=1000000 --set update_host_index=true --set update_capture=false \
    --set update_capture_width_step=16 --set update_capture_row_step=8 --set update_capture_group_step=8 \
    --set grammar_fast_path=true --set fast_puzzle_draw=true --set prefetch_puzzle_draw=true --set prefetch_encode=true \
    --set compile_update=true --set grammar_gpu=$3 > $O/stdout.log 2>&1
  echo "rc=$? $(tail -n 1 $O/stdout.log | cut -c1-160)"
done
echo "=== r143 done $(date -u +%FT%TZ)"
