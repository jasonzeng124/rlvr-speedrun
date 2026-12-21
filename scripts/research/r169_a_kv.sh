#!/bin/bash
# r169 (LOG 2026-12-19): track A sampling time against vLLM's KV cache size on the H200. Timing only, not a screen.
# r165 (A 008's config) runs vLLM at gpu_memory 0.35, which holds 400,480 KV tokens; a late step's 768 completions
# (prompt plus ~700 tokens each) need about 650k, so vLLM cannot run the whole batch at once. Sampling is ~19 s of a
# ~32 s late step. Arms: vllm_gpu_memory 0.35 (control), 0.50, 0.70, alone on the GPU (no trainer), with A 007 seed 0's
# final weights (late-run completion lengths) and A's training stream. Read (set before the run): the constrained
# calls' median wall per call; an arm counts if it is at least 15 % below kv035. If one counts, the next step is an
# off-by-default option that frees vLLM's memory during the update (vLLM sleep mode) so the larger cache fits beside
# the trainer, checked end to end against r165's step time and memory peak.
# Submit from slurm_logs inside `bash -lc`, e.g.
#   sbatch -p mit_normal_gpu --time=02:30:00 --gres=gpu:h200:1 -c 16 --mem=96G --exclude=<list> -J rlvr-worker \
#     -o /home/zjason/rlvr-screens/slurm_logs/r169_%j.out /home/zjason/rlvr-screens/scripts/research/r169_a_kv.sh
# It runs from a frozen copy (~/speed169: rlvr_speedrun, profile_sampling.py, the r169 configs); results go to the checkout.
cd /home/zjason/speed169 || exit 2
R=/home/zjason/rlvr-screens
M=/home/zjason/orcd/pool/rlvr-ckpts/records/v3/track_a/007_fp32_mal0_p96_cos583_s467_ent05_keepbest/seeds/0/final
ok=/tmp/r169ok.$SLURM_JOB_ID
rm -f $ok
( stat /home/zjason/orcd/pool/vllm-venv/bin/activate >/dev/null && /home/zjason/orcd/pool/vllm-venv/bin/python -c pass \
  && ls $M/config.json >/dev/null && touch $ok ) &
for i in $(seq 1 60); do [ -e $ok ] && break; sleep 5; done
[ -e $ok ] || { echo "=== pool venv or weights unreadable in 300 s on $(hostname); exiting"; exit 3; }
rm -f $ok
echo "=== r169 on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date -u +%FT%TZ)"
lib=$(g++ -print-file-name=libstdc++.so.6)
[[ $lib == /* ]] && export LD_LIBRARY_PATH=$(dirname $lib)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
source /home/zjason/orcd/pool/vllm-venv/bin/activate
module load cuda/13.0.1
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$HOME/.cache/huggingface \
  HF_HUB_OFFLINE=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8
for arm in kv035 kv050 kv070; do
  O=$R/calibration/research_r169/$arm/seeds/0
  mkdir -p $O
  echo "=== r169 $arm $(date -u +%FT%TZ)"
  python scripts/research/profile_sampling.py --config calibration/research_r169/$arm/config.json --model $M \
    --reps 10 --warmup 3 --profile-reps 0 > $O/stdout.log 2>&1
  echo "rc=$? $(grep -m1 'GPU KV cache size' $O/stdout.log | cut -c1-160)"
  grep '^{' $O/stdout.log > $O/profile.jsonl
  cat $O/profile.jsonl
done
echo "=== r169 done $(date -u +%FT%TZ)"
