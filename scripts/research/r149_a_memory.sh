#!/bin/bash
# r149 (LOG 2026-11-29): track A update speed on the H200, the record GPU (INBOX ecb6a0f, "try harder" on speed).
# Same maths only: activation checkpointing off (grad_checkpoint), the shared group prompt (share_group_prompt, in
# D 008) and a larger micro-batch, against A 007's own settings (checkpointing on, 8,192-token micro-batches). r103
# found the update 40 % of A's step and the backward 67 % of the update; checkpointing off did not fit an 80 GB H100 at
# 8,192 tokens, and the H200 (141 GB, vLLM keeps 35 %) was left open. Timing only: A 007's config, Qwen3-1.7B-Base,
# seed 0, 40 timed updates per arm plus one profiled, the parts timer on. Read (set before the run): update seconds
# per 1,000 update tokens, median over steps 5-40; an arm counts if it is at least 10 % below the control and its
# gpu_mem_gb stays at or under 135 GB. Equivalence: step 1 samples the same completions in every arm (same weights,
# same seed), so step 1's loss and grad_norm must match the control's within bf16 tolerance.
# Submit from slurm_logs inside `bash -lc`, e.g.
#   sbatch -p mit_normal_gpu --time=02:30:00 --gres=gpu:h200:1 -c 16 --mem=96G --exclude=node5100 -J rlvr-prep \
#     -o /home/zjason/rlvr-screens/slurm_logs/r149_%j.out /home/zjason/rlvr-screens/scripts/research/r149_a_memory.sh
# It runs from a frozen copy of the code (~/speed149: rlvr_speedrun, profile_update.py, A 007's config) so the
# checkout can change while it waits; results go to the checkout.
cd /home/zjason/speed149 || exit 2
R=/home/zjason/rlvr-screens
C=records/v3/track_a/007_fp32_mal0_p96_cos583_s467_ent05_keepbest/config.json
M=Qwen/Qwen3-1.7B-Base
ok=/tmp/r149ok.$SLURM_JOB_ID
rm -f $ok
( stat /home/zjason/orcd/pool/vllm-venv/bin/activate >/dev/null && /home/zjason/orcd/pool/vllm-venv/bin/python -c pass \
  && touch $ok ) &
for i in $(seq 1 60); do [ -e $ok ] && break; sleep 5; done
[ -e $ok ] || { echo "=== pool venv unreadable in 300 s on $(hostname); exiting"; exit 3; }
rm -f $ok
echo "=== r149 on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date -u +%FT%TZ)"
lib=$(g++ -print-file-name=libstdc++.so.6)
[[ $lib == /* ]] && export LD_LIBRARY_PATH=$(dirname $lib)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
source /home/zjason/orcd/pool/vllm-venv/bin/activate
module load cuda/13.0.1
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$HOME/.cache/huggingface \
  HF_HUB_OFFLINE=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8
run() {
  local arm=$1; shift
  local O=$R/calibration/research_r149/$arm/seeds/0
  mkdir -p $O/run
  echo "=== r149 $arm $(date -u +%FT%TZ)"
  python scripts/research/profile_update.py --config $C --model $M --out $O/profile.json --warm 40 --steps 1 --parts \
    --out-dir $O/run --seed 0 "$@" > $O/stdout.log 2>&1
  echo "rc=$? $(tail -n 1 $O/stdout.log | cut -c1-160)"
}
run ctl
run nockpt --set grad_checkpoint=false
run nockpt_shared --set grad_checkpoint=false --set share_group_prompt=true
run nockpt_shared16k --set grad_checkpoint=false --set share_group_prompt=true --set micro_batch_tokens=16384
echo "=== r149 done $(date -u +%FT%TZ)"
