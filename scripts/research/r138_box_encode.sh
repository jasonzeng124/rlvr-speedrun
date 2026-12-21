#!/usr/bin/env bash
# r138 (LOG 2026-11-25 23:22): prefetch_encode's quick benchmark on a second idle H100 of the 11-25 box, beside r137.
# prefetch_encode moves the prompts' tokenization into the draw thread; tests/test_grpo.py checks that the tensors and
# the logged steps are the same, so by the standing rule (INBOX c5e94e0) it needs this benchmark and then goes on in
# new configs. Arms, r137's profile setup (300 timed updates, --parts, every other training-neutral option on):
#   pre_noenc   prefetch_puzzle_draw and grammar_fast_path on, prefetch_encode off (r137's allon)
#   pre_enc     the same with prefetch_encode on
# seeds 0 and 1 each, alternating, read as the median wall_s step over steps 100-299, arm against arm, plus s_encode.
# The code is ~/speed138, a copy of this commit's rlvr_speedrun and scripts/research piped over ssh, data linked to the
# box checkout's. A GPU is idle as in r137 (no compute process, no claimed running file, twice 120 s apart) and is
# not the one r137's log names; it looks only after r137 has taken its GPU. No item starts after 10:00Z; each has a 40-minute limit.
#   setsid nohup bash ~/speed138/scripts/research/r138_box_encode.sh >~/rlvr-screens/slurm_logs/r138_box.out 2>&1 &
# 11-26 07:50Z: update_capture is off here. Its graphs ran the 80 GB H100 out of memory (fast_only 0, rc=1), and
# the box's screens train without it, so the H100 timing is read without it.
set -uo pipefail
code=$HOME/speed138
box=$HOME/rlvr-screens
out=$box/calibration/research_r138
W=$HOME/orcd/pool/rlvr-ckpts/records/v3/track_d/007_dm_math_sil64c05_batched_muon56/seeds/0/pretrained
last_start=$(( $(cat /etc/rlvr-box.end) - 90 * 60 ))
log() { echo "=== r138 $* $(date -u +%FT%TZ)"; }

idle() {  # the indices of GPUs with no compute process, no claimed running file, and not r137's
  local busy i u r137
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
  r137=$(grep -o 'GPU [0-9]* idle' "$box/slurm_logs/r137_box.out" 2>/dev/null | head -1 | cut -d' ' -f2)
  while IFS=', ' read -r i u; do
    [[ $i == "$r137" ]] && continue
    grep -q "$u" <<<"$busy" && continue
    compgen -G "$box/queue/running/*-g$i-*" >/dev/null && [[ -n $(cat "$box"/queue/running/*-g"$i"-* 2>/dev/null) ]] && continue
    echo "$i"
  done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
}

gpu=""
while [[ -z $gpu ]]; do
  (( $(date +%s) < last_start )) || { log "no idle GPU before 10:00Z; nothing run"; exit 0; }
  grep -q 'idle; starting' "$box/slurm_logs/r137_box.out" 2>/dev/null || { sleep 300; continue; }  # r137 picks first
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

profile() {  # arm seed prefetch_encode
  local O=$out/$1/seeds/$2
  mkdir -p "$O/run"
  log "$1 seed $2 on GPU $gpu"
  timeout 40m python scripts/research/profile_update.py --config calibration/research_r106/final_native_ctl/config.json \
    --model "$W" --out "$O/profile.json" --warm 300 --steps 2 --parts --out-dir "$O/run" --set max_steps=1000000 \
    --set update_host_index=true --set update_capture=false --set update_capture_width_step=16 \
    --set update_capture_row_step=8 --set update_capture_group_step=8 --set grammar_fast_path=true \
    --set fast_puzzle_draw=true --set prefetch_puzzle_draw=true --set prefetch_encode="$3" >"$O/stdout.log" 2>&1
  echo "rc=$? $(tail -n 1 "$O/stdout.log" | cut -c1-160)"
}

for item in "pre_noenc 0 false" "pre_enc 0 true" "pre_enc 1 true" "pre_noenc 1 false"; do
  (( $(date +%s) < last_start )) || { log "10:00Z reached; stopping before: $item"; break; }
  # shellcheck disable=SC2086
  profile $item
done
log done
