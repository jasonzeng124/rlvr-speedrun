#!/usr/bin/env bash
# r137 (LOG 2026-11-25 23:13): the speed checks on an H100 of the 11-25 box (INBOX ecb6a0f allows them there). The box's
# r108 items end at 07:15Z-09:10Z, too late for another 17,400 s r108 seed before the block ends, so the first idle GPU
# runs these short items one after another:
#   fast_only, fast_prefetch   r136's two arms (r134's setup: 300 timed updates, --parts), read as the median wall_s
#                              step over steps 100-299, arm against arm; then both again as seeds/1 for the noise
#   allon                      the same with grammar_fast_path on too (every training-neutral option the new configs
#                              set), the parts profile for the step audit
#   capcompile                 r135's check (scripts/research/check_capture_compile.py): compile_update inside
#                              update_capture, its equivalence rule and benchmark
# The box's own checkout runs older code (its queue items' commit), so the code comes from ~/speed137, a copy of this
# commit's rlvr_speedrun and scripts/research piped over ssh, with data linked to the box checkout's. The weights are
# D 007 seed 0's pretrained checkpoint on the box (records/v3/track_d/007.../seeds/0/pretrained); the B200 runs use
# r93's d007s0_final, so H100 and B200 times compare within a machine only. Results land in the box checkout's
# calibration/research_r137/<arm>/seeds/<n>/, which the box's push sends to S3. A GPU is idle when it has no compute
# process and its queue worker's running file is absent or empty, twice 120 s apart. No item starts after 10:00Z
# (the block ends 11:30Z) and each has a 40-minute limit.
#   setsid nohup bash ~/speed137/scripts/research/r137_box_speed.sh >~/rlvr-screens/slurm_logs/r137_box.out 2>&1 &
# 11-26 07:50Z: update_capture is off here. Its graphs ran the 80 GB H100 out of memory (fast_only 0, rc=1), and
# the box's screens train without it, so the H100 timing is read without it.
set -uo pipefail
code=$HOME/speed137
box=$HOME/rlvr-screens
out=$box/calibration/research_r137
W=$HOME/orcd/pool/rlvr-ckpts/records/v3/track_d/007_dm_math_sil64c05_batched_muon56/seeds/0/pretrained
last_start=$(( $(cat /etc/rlvr-box.end) - 90 * 60 ))
log() { echo "=== r137 $* $(date -u +%FT%TZ)"; }

idle() {  # the indices of GPUs with no compute process and no claimed running file
  local busy i u
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
  while IFS=', ' read -r i u; do
    grep -q "$u" <<<"$busy" && continue
    compgen -G "$box/queue/running/*-g$i-*" >/dev/null && [[ -n $(cat "$box"/queue/running/*-g"$i"-* 2>/dev/null) ]] && continue
    echo "$i"
  done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
}

gpu=""
while [[ -z $gpu ]]; do
  (( $(date +%s) < last_start )) || { log "no idle GPU before 10:00Z; nothing run"; exit 0; }
  first=$(idle | head -1)
  if [[ -n $first ]]; then
    sleep 120
    grep -qx "$first" <<<"$(idle)" && gpu=$first  # not idle | grep -q: under pipefail, SIGPIPE fails it
  else
    sleep 300
  fi
done
log "GPU $gpu idle; starting"

source "$HOME/orcd/pool/vllm-venv/bin/activate"
export CUDA_VISIBLE_DEVICES=$gpu CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$HOME/.cache/huggingface HF_HUB_OFFLINE=1 \
  PYTHONPATH=$code OMP_NUM_THREADS=8
cd "$code" || exit 2

profile() {  # arm seed prefetch grammar
  local O=$out/$1/seeds/$2
  mkdir -p "$O/run"
  log "$1 seed $2 on GPU $gpu"
  timeout 40m python scripts/research/profile_update.py --config calibration/research_r106/final_native_ctl/config.json \
    --model "$W" --out "$O/profile.json" --warm 300 --steps 2 --parts --out-dir "$O/run" --set max_steps=1000000 \
    --set update_host_index=true --set update_capture=false --set update_capture_width_step=16 \
    --set update_capture_row_step=8 --set update_capture_group_step=8 --set grammar_fast_path="$4" \
    --set fast_puzzle_draw=true --set prefetch_puzzle_draw="$3" >"$O/stdout.log" 2>&1
  echo "rc=$? $(tail -n 1 "$O/stdout.log" | cut -c1-160)"
}

items=("profile fast_only 0 false false" "profile fast_prefetch 0 true false" "profile allon 0 true true" "capcompile"
       "profile fast_only 1 false false" "profile fast_prefetch 1 true false")
for item in "${items[@]}"; do
  (( $(date +%s) < last_start )) || { log "10:00Z reached; stopping before: $item"; break; }
  if [[ $item == capcompile ]]; then
    O=$out/capcompile/seeds/0
    mkdir -p "$O"
    log "capcompile on GPU $gpu"
    timeout 40m python scripts/research/check_capture_compile.py --model "$W" --out "$O/check.json" >"$O/stdout.log" 2>&1
    echo "rc=$? $(grep -o '"rule_met": [a-z]*' "$O/stdout.log" | tail -1) $(grep -o '"speedup": [0-9.]*' "$O/stdout.log" | tail -1)"
  else
    $item
  fi
done
log done
