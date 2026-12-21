#!/usr/bin/env bash
# r141 (LOG 2026-11-26 04:2x): compile_update with update_capture against compile_update alone, at the same time on
# four idle H100s of the 11-25 box. In r140 compile_update cut the peak from 75 to 66 GB, so the capture, which ran
# the 80 GB H100 out of memory without it (r137 fast_only 0), may fit now. Arms (both compile_update on):
#   cap_on   update_capture on (fixed masks, LOG 11-26 03:3x)
#   cap_off  update_capture off (r140's comp_on)
# Two rounds, the arms swapping GPUs between them, as r139/r140. A run out of memory says the capture still does not fit.
#   setsid nohup bash ~/speed140/scripts/research/r141_box_capcomp.sh 1 2 6 7 >~/rlvr-screens/slurm_logs/r141_box.out 2>&1 </dev/null &
set -uo pipefail
code=$HOME/speed140
box=$HOME/rlvr-screens
out=$box/calibration/research_r141
W=$HOME/orcd/pool/rlvr-ckpts/records/v3/track_d/007_dm_math_sil64c05_batched_muon56/seeds/0/pretrained
last_start=$(( $(cat /etc/rlvr-box.end) - 90 * 60 ))
log() { echo "=== r141 $* $(date -u +%FT%TZ)"; }
(( $# == 4 )) || { echo "usage: $0 A B C D"; exit 2; }
gpus=("$@")

free() {  # GPU index -> 0 when it has no compute process and no claimed running file
  local u
  u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$1")
  grep -q "$u" <<<"$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)" && return 1
  compgen -G "$box/queue/running/*-g$1-*" >/dev/null && [[ -n $(cat "$box"/queue/running/*-g"$1"-* 2>/dev/null) ]] && return 1
  return 0
}

source "$HOME/orcd/pool/vllm-venv/bin/activate"
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=$HOME/.cache/huggingface HF_HUB_OFFLINE=1 \
  PYTHONPATH=$code OMP_NUM_THREADS=8
cd "$code" || exit 2

profile() {  # gpu arm seed update_capture
  local O=$out/$2/seeds/$3
  mkdir -p "$O/run"
  log "$2 seed $3 on GPU $1"
  CUDA_VISIBLE_DEVICES=$1 timeout 45m python scripts/research/profile_update.py \
    --config calibration/research_r106/final_native_ctl/config.json \
    --model "$W" --out "$O/profile.json" --warm 300 --steps 2 --parts --out-dir "$O/run" --set max_steps=1000000 \
    --set update_host_index=true --set update_capture="$4" --set update_capture_width_step=16 \
    --set update_capture_row_step=8 --set update_capture_group_step=8 --set grammar_fast_path=true \
    --set fast_puzzle_draw=true --set prefetch_puzzle_draw=true --set prefetch_encode=true --set compile_update=true >"$O/stdout.log" 2>&1
  echo "rc=$? $2 $3 $(tail -n 1 "$O/stdout.log" | cut -c1-120)"
}

round() {  # seeds s0 s1, then the on GPUs and the off GPUs
  local s0=$1 s1=$2 on0=$3 on1=$4 off0=$5 off1=$6 g
  (( $(date +%s) < last_start )) || { log "10:00Z reached; round with seeds $s0 $s1 not run"; return 1; }
  for g in "$on0" "$on1" "$off0" "$off1"; do free "$g" || { log "GPU $g busy; round with seeds $s0 $s1 not run"; return 1; }; done
  profile "$on0" cap_on "$s0" true & profile "$off0" cap_off "$s0" false &
  profile "$on1" cap_on "$s1" true & profile "$off1" cap_off "$s1" false &
  wait
}

log "GPUs ${gpus[*]}; starting"
round 0 1 "${gpus[0]}" "${gpus[2]}" "${gpus[1]}" "${gpus[3]}" && round 2 3 "${gpus[1]}" "${gpus[3]}" "${gpus[0]}" "${gpus[2]}"
log done
