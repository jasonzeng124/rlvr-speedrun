#!/bin/bash
# r145 (LOG 2026-11-26): r144's capture+compile check failed its rule on the H200 (compiled vs fp32 cos 0.980, rel
# err 0.209, captured 0.9945 / 0.104), while it passed on the B200 (r135) and the H100 (r137), and the captured
# path's own error to fp32 differed by 5-20x between those runs. The check is one batch; this repeats it on an H200
# with batch seeds 1-5 (rule unchanged: a seed passes if compiled is no further from fp32 than captured), to tell a
# systematic H200 difference from batch-to-batch spread.
#   sbatch -p mit_preemptable --time=00:45:00 --gres=gpu:h200:1 -c 16 --mem=96G --exclude=node5100 -J rlvr-prep \
#     -o /home/zjason/rlvr-screens/slurm_logs/r145_%j.out /home/zjason/rlvr-screens/scripts/research/r145_h200_check_seeds.sh
cd /home/zjason/rlvr-screens || exit 2
W=/home/zjason/orcd/pool/rlvr-ckpts/calibration/research_r93/d007s0_final/seeds/0/pretrained
C=calibration/research_r106/final_native_ctl/config.json
ok=/tmp/r145ok.$SLURM_JOB_ID
rm -f $ok
( stat /home/zjason/orcd/pool/vllm-venv/bin/activate >/dev/null && /home/zjason/orcd/pool/vllm-venv/bin/python -c pass \
  && stat $W/model.safetensors >/dev/null && touch $ok ) &
for i in $(seq 1 60); do [ -e $ok ] && break; sleep 5; done
[ -e $ok ] || { echo "=== pool venv or weights unreadable in 300 s on $(hostname); exiting"; exit 3; }
rm -f $ok
echo "=== r145 on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date -u +%FT%TZ)"
lib=$(g++ -print-file-name=libstdc++.so.6)
[[ $lib == /* ]] && export LD_LIBRARY_PATH=$(dirname $lib)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
source /home/zjason/orcd/pool/vllm-venv/bin/activate
module load cuda/13.0.1
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$HOME/.cache/huggingface \
  HF_HUB_OFFLINE=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8
for seed in 1 2 3 4 5; do
  O=calibration/research_r145/check_s$seed
  mkdir -p $O
  echo "=== r145 check seed $seed $(date -u +%FT%TZ)"
  python scripts/research/check_capture_compile.py --model $W --out $O/check.json --seed $seed > $O/stdout.log 2>&1
  echo "rc=$? $(/usr/bin/grep -E 'rule_met|speedup' $O/stdout.log | tr -d '\n' | cut -c1-160)"
done
echo "=== r145 done $(date -u +%FT%TZ)"
