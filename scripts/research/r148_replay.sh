#!/bin/bash
# r148 (LOG 2026-11-28): prefetch_replay, on against off (INBOX ecb6a0f, speed). With sil_rows 64 and constrain_answer
# the step builds its replayed rows (`_replay_batch`: draw, encode, fill, allowed sets) inline before the update,
# about 14-16 ms a step on the critical path. prefetch_replay builds them on a background thread while the step samples
# (training-equivalent: the buffer is added to only after the update; the CPU tests check the same batches and the same
# run). Timing only, r147's profile setup on one B200 with the new-config options on, 300 timed updates, seeds 0 and 1,
# off and on interleaved. The code is the frozen copy in ~/speed148 (the checkout's grpo.py stays as r147 reads it).
# The read is the median step time over steps 100-299, on against off, and the replay_batch part.
# Submit from slurm_logs inside `bash -lc`, e.g.
#   sbatch -p mit_preemptable --time=02:00:00 --gres=gpu:b200:1 -c 16 --mem=96G \
#     --exclude=node5500-c1,node5800-c1,node5702-c1 -J rlvr-prep \
#     -o /home/zjason/rlvr-screens/slurm_logs/r148_%j.out /home/zjason/rlvr-screens/scripts/research/r148_replay.sh
cd /home/zjason/speed148 || exit 2
W=/home/zjason/orcd/pool/rlvr-ckpts/calibration/research_r93/d007s0_final/seeds/0/pretrained
C=/home/zjason/rlvr-screens/calibration/research_r106/final_native_ctl/config.json
R=/home/zjason/rlvr-screens/calibration/research_r148
ok=/tmp/r148ok.$SLURM_JOB_ID
rm -f $ok
( stat /home/zjason/orcd/pool/vllm-venv/bin/activate >/dev/null && /home/zjason/orcd/pool/vllm-venv/bin/python -c pass \
  && stat $W/model.safetensors >/dev/null && touch $ok ) &
for i in $(seq 1 60); do [ -e $ok ] && break; sleep 5; done
[ -e $ok ] || { echo "=== pool venv or weights unreadable in 300 s on $(hostname); exiting"; exit 3; }
rm -f $ok
echo "=== r148 on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date -u +%FT%TZ)"
lib=$(g++ -print-file-name=libstdc++.so.6)
[[ $lib == /* ]] && export LD_LIBRARY_PATH=$(dirname $lib)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
source /home/zjason/orcd/pool/vllm-venv/bin/activate
module load cuda/13.0.1
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$HOME/.cache/huggingface \
  HF_HUB_OFFLINE=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8
python -c "import rlvr_speedrun.grpo as g; assert '/speed148/rlvr_speedrun/' in g.__file__, g.__file__; assert hasattr(g.GRPOConfig, 'prefetch_replay')" || exit 4
for seed in 0 1; do
  for arm in off on; do
    O=$R/rb_$arm/seeds/$seed
    on=false; [ $arm = on ] && on=true
    mkdir -p $O/run
    echo "=== r148 rb_$arm seed $seed $(date -u +%FT%TZ)"
    python scripts/research/profile_update.py --config $C --model $W --out $O/profile.json --warm 300 --steps 2 --parts \
      --out-dir $O/run --seed $seed --set max_steps=1000000 --set update_host_index=true --set update_capture=true \
      --set update_capture_width_step=16 --set update_capture_row_step=8 --set update_capture_group_step=8 \
      --set grammar_fast_path=true --set fast_puzzle_draw=true --set prefetch_puzzle_draw=true --set prefetch_encode=true \
      --set compile_update=true --set prefetch_replay=$on > $O/stdout.log 2>&1
    echo "rc=$? $(tail -n 1 $O/stdout.log | cut -c1-160)"
  done
done
echo "=== r148 done $(date -u +%FT%TZ)"
