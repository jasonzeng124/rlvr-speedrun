#!/usr/bin/env bash
# r139 (LOG 2026-11-26 03:4x): grammar_fast_path on against off, run at the same time on four idle H100s of the 11-25
# box, so both arms see the same CPU load. r137/r138 found it about 0.2 s a step slower on the H100, but those runs
# compared one GPU against another at slightly different times. Two rounds, the arms swapping GPUs between them:
#   round 1: on seeds 0,1 on GPUs A,C; off seeds 0,1 on GPUs B,D
#   round 2: on seeds 2,3 on GPUs B,D; off seeds 2,3 on GPUs A,C
# r138's profile setup (300 timed updates, --parts, update_capture off, prefetch_puzzle_draw and prefetch_encode on),
# read as the median step (difference of wall_s) over steps 100-299, arm against arm within each round.
# The code is ~/speed138 (r138's copy; grammar_fast_path's code is the same in this commit). GPUs are given on the
# command line and each must have no compute process and no claimed running file when a round starts.
#   setsid nohup bash ~/speed138/scripts/research/r139_box_gfp.sh 1 2 6 7 >~/rlvr-screens/slurm_logs/r139_box.out 2>&1 &
set -uo pipefail
code=$HOME/speed138
box=$HOME/rlvr-screens
out=$box/calibration/research_r139
W=$HOME/orcd/pool/rlvr-ckpts/records/v3/track_d/007_dm_math_sil64c05_batched_muon56/seeds/0/pretrained
last_start=$(( $(cat /etc/rlvr-box.end) - 90 * 60 ))
log() { echo "=== r139 $* $(date -u +%FT%TZ)"; }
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

profile() {  # gpu arm seed grammar_fast_path
  local O=$out/$2/seeds/$3
  mkdir -p "$O/run"
  log "$2 seed $3 on GPU $1"
  CUDA_VISIBLE_DEVICES=$1 timeout 40m python scripts/research/profile_update.py \
    --config calibration/research_r106/final_native_ctl/config.json \
    --model "$W" --out "$O/profile.json" --warm 300 --steps 2 --parts --out-dir "$O/run" --set max_steps=1000000 \
    --set update_host_index=true --set update_capture=false --set update_capture_width_step=16 \
    --set update_capture_row_step=8 --set update_capture_group_step=8 --set grammar_fast_path="$4" \
    --set fast_puzzle_draw=true --set prefetch_puzzle_draw=true --set prefetch_encode=true >"$O/stdout.log" 2>&1
  echo "rc=$? $2 $3 $(tail -n 1 "$O/stdout.log" | cut -c1-120)"
}

round() {  # seeds s0 s1, then the on GPUs and the off GPUs
  local s0=$1 s1=$2 on0=$3 on1=$4 off0=$5 off1=$6 g
  (( $(date +%s) < last_start )) || { log "10:00Z reached; round with seeds $s0 $s1 not run"; return 1; }
  for g in "$on0" "$on1" "$off0" "$off1"; do free "$g" || { log "GPU $g busy; round with seeds $s0 $s1 not run"; return 1; }; done
  profile "$on0" gfp_on "$s0" true & profile "$off0" gfp_off "$s0" false &
  profile "$on1" gfp_on "$s1" true & profile "$off1" gfp_off "$s1" false &
  wait
}

log "GPUs ${gpus[*]}; starting"
round 0 1 "${gpus[0]}" "${gpus[2]}" "${gpus[1]}" "${gpus[3]}" && round 2 3 "${gpus[1]}" "${gpus[3]}" "${gpus[0]}" "${gpus[2]}"
log done
