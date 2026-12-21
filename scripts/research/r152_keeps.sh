#!/bin/bash
# r152 (LOG 2026-11-30): fast_plan_mask with replay_keeps_allowed and replay_keeps_prompt, on against off (INBOX
# ecb6a0f, speed). All three leave training the same (tests/test_fast_plan_mask.py, tests/test_replay_keeps.py) and
# went on in new configs from their login-node benchmarks (setup_plan 13.7 -> 6.9 ms; the replay batch 12.4 -> 2.2 ms).
# This checks them on a GPU node. Timing only: r151's setup (r147's profile, one B200, the new-config options on,
# fast_reward on in both arms), 300 timed updates, seeds 0 and 1, off and on interleaved. The code is the frozen copy
# in ~/speed152. The read is the median step over steps 100-299, on against off, and the parts setup_plan,
# rb_allowed and rb_encode. If on is slower than off on both seeds, the three come back off in new configs.
# Submit from slurm_logs inside `bash -lc`, e.g.
#   sbatch -p mit_preemptable --time=02:00:00 --gres=gpu:b200:1 -c 16 --mem=96G \
#     --exclude=node5500-c1,node5800-c1,node5702-c1 -J rlvr-prep \
#     -o /home/zjason/rlvr-screens/slurm_logs/r152_%j.out /home/zjason/rlvr-screens/scripts/research/r152_keeps.sh
cd /home/zjason/speed152 || exit 2
W=/home/zjason/orcd/pool/rlvr-ckpts/calibration/research_r93/d007s0_final/seeds/0/pretrained
C=/home/zjason/rlvr-screens/calibration/research_r106/final_native_ctl/config.json
R=/home/zjason/rlvr-screens/calibration/research_r152
ok=/tmp/r152ok.$SLURM_JOB_ID
rm -f $ok
( stat /home/zjason/orcd/pool/vllm-venv/bin/activate >/dev/null && /home/zjason/orcd/pool/vllm-venv/bin/python -c pass \
  && stat $W/model.safetensors >/dev/null && touch $ok ) &
for i in $(seq 1 60); do [ -e $ok ] && break; sleep 5; done
[ -e $ok ] || { echo "=== pool venv or weights unreadable in 300 s on $(hostname); exiting"; exit 3; }
rm -f $ok
echo "=== r152 on $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) $(date -u +%FT%TZ)"
lib=$(g++ -print-file-name=libstdc++.so.6)
[[ $lib == /* ]] && export LD_LIBRARY_PATH=$(dirname $lib)${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
source /home/zjason/orcd/pool/vllm-venv/bin/activate
module load cuda/13.0.1
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$HOME/.cache/huggingface \
  HF_HUB_OFFLINE=1 PYTHONPATH=$PWD OMP_NUM_THREADS=8
python -c "import rlvr_speedrun.grpo as g; assert '/speed152/rlvr_speedrun/' in g.__file__, g.__file__; assert hasattr(g.GRPOConfig, 'replay_keeps_prompt')" || exit 4
for seed in 0 1; do
  for arm in off on; do
    O=$R/rk_$arm/seeds/$seed
    on=false; [ $arm = on ] && on=true
    mkdir -p $O/run
    echo "=== r152 rk_$arm seed $seed $(date -u +%FT%TZ)"
    python scripts/research/profile_update.py --config $C --model $W --out $O/profile.json --warm 300 --steps 2 --parts \
      --out-dir $O/run --seed $seed --set max_steps=1000000 --set update_host_index=true --set update_capture=true \
      --set update_capture_width_step=16 --set update_capture_row_step=8 --set update_capture_group_step=8 \
      --set grammar_fast_path=true --set fast_puzzle_draw=true --set prefetch_puzzle_draw=true --set prefetch_encode=true \
      --set compile_update=true --set fast_reward=true \
      --set fast_plan_mask=$on --set replay_keeps_allowed=$on --set replay_keeps_prompt=$on > $O/stdout.log 2>&1
    echo "rc=$? $(tail -n 1 $O/stdout.log | cut -c1-160)"
  done
done
echo "=== r152 done $(date -u +%FT%TZ)"
