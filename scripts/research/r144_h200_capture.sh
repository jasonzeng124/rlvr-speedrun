#!/bin/bash
# r144 (LOG 2026-11-26): update_capture with compile_update on one H200, before the 11-28 H200 box. r141 found the
# pair OOMs once in four on the 80 GB H100; r135 found it equal and 37 ms an update faster on the B200 with 21.5 GB
# peak. First check_capture_compile.py (as r135), then r143's profile setup (300 timed updates, --parts, the
# new-config options on, compile_update on) with update_capture on and off, in the order on, off, off, on (seeds 0
# and 1 of each). The read: the median update (wall_s_unprofiled) and step over steps 100-299, OOMs, peak memory.
#   sbatch -p mit_preemptable --time=01:00:00 --gres=gpu:h200:1 -c 16 --mem=96G --exclude=node5100 -J rlvr-prep \
#     -o /home/zjason/rlvr-screens/slurm_logs/r144_%j.out /home/zjason/rlvr-screens/scripts/research/r144_h200_capture.sh
cd /home/zjason/rlvr-screens || exit 2
W=/home/zjason/orcd/pool/rlvr-ckpts/calibration/research_r93/d007s0_final/seeds/0/pretrained
C=calibration/research_r106/final_native_ctl/config.json
ok=/tmp/r144ok.$SLURM_JOB_ID
rm -f $ok
( stat /home/zjason/orcd/pool/vllm-venv/bin/activate >/dev/null && /home/zjason/orcd/pool/vllm-venv/bin/python -c pass \
  && stat $W/model.safetensors >/dev/null && touch $ok ) &
for i in $(seq 1 60); do [ -e $ok ] && break; sleep 5; done
[ -e $ok ] || { echo "=== pool venv or weights unreadable in 300 s on $(hostname); exiting"; exit 3; }
rm -f $ok
echo "=== r144 on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date -u +%FT%TZ)"
lib=$(g++ -print-file-name=libstdc++.so.6)
[[ $lib == /* ]] && export LD_LIBRARY_PATH=$(dirname $lib)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
source /home/zjason/orcd/pool/vllm-venv/bin/activate
module load cuda/13.0.1
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$HOME/.cache/huggingface \
  HF_HUB_OFFLINE=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8
O=calibration/research_r144/check
mkdir -p $O
echo "=== r144 check $(date -u +%FT%TZ)"
python scripts/research/check_capture_compile.py --model $W --out $O/check.json > $O/stdout.log 2>&1
echo "rc=$? $(/usr/bin/grep -E 'rule_met|speedup' $O/stdout.log | tr -d '\n' | cut -c1-160)"
for pair in "cap_on 0 true" "cap_off 0 false" "cap_off 1 false" "cap_on 1 true"; do
  set -- $pair
  O=calibration/research_r144/$1/seeds/$2
  mkdir -p $O/run
  echo "=== r144 $1 seed $2 $(date -u +%FT%TZ)"
  python scripts/research/profile_update.py --config $C --model $W --out $O/profile.json --warm 300 --steps 2 --parts \
    --out-dir $O/run --seed $2 --set max_steps=1000000 --set update_host_index=true --set update_capture=$3 \
    --set update_capture_width_step=16 --set update_capture_row_step=8 --set update_capture_group_step=8 \
    --set grammar_fast_path=true --set fast_puzzle_draw=true --set prefetch_puzzle_draw=true --set prefetch_encode=true \
    --set compile_update=true > $O/stdout.log 2>&1
  echo "rc=$? $(tail -n 1 $O/stdout.log | cut -c1-160)"
done
echo "=== r144 done $(date -u +%FT%TZ)"
