#!/usr/bin/env bash
# r142 (LOG 2026-11-26 04:3x): --ddp-overlap's GPU benchmark (LOG 11-25 15:30), on four idle H100s of the 11-25 box.
# Two 2-GPU arms at the same time, U25's check layout (D 007's shape, 768 x 12, Muon lr 4e-3, fused loss,
# mix_0.2.bin, micro-batch 64, 131,072 tokens a step, 1,000 steps), two rounds with the arms swapping GPU pairs:
#   round 1: ddp (--ddp) on GPUs A,B; overlap (--ddp --ddp-overlap) on GPUs C,D
#   round 2: overlap on A,B; ddp on C,D
# Read: steady tokens a second (step 500 to the last logged row, as u25_ddp_read.py), arm against arm within a
# round, and the final val loss. The code is ~/speed140 with this commit's scripts/pretrain_scratch.py copied in.
# No round starts after 10:00Z; GPUs must have no compute process and no claimed running file.
#   setsid nohup bash ~/speed140/scripts/research/r142_box_ddpov.sh 0 3 4 5 >~/rlvr-screens/slurm_logs/r142_box.out 2>&1 &
set -uo pipefail
code=$HOME/speed140
box=$HOME/rlvr-screens
out=$box/calibration/research_r142
DATA=$HOME/orcd/pool/data
tmp=/tmp/r142
last_start=$(( $(cat /etc/rlvr-box.end) - 90 * 60 ))
log() { echo "=== r142 $* $(date -u +%FT%TZ)"; }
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
export CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH OMP_NUM_THREADS=8
# 09:25Z: NCCL's NVLink SHARP setup failed on this box (CUDA error 401 binding NVLS multicast memory), so NVLS is off
# for both arms.
export NCCL_NVLS_ENABLE=0
cd "$code" || exit 2
common=(--tokens "$DATA/dm_math/mix_0.2.bin" --tokenizer "$DATA/tinyllama-tokenizer" --width 768 --layers 12
        --micro-batch 64 --batch-tokens 131072 --max-tokens 131072000 --minutes 60 --fused-loss --optimizer muon
        --lr 4e-3 --seed 0)

arm() {  # gpu-pair round arm-name extra-flags...
  local pair=$1 r=$2 name=$3
  shift 3
  local O=$out/$name/round$r
  mkdir -p "$O"
  log "$name round $r on GPUs $pair"
  CUDA_VISIBLE_DEVICES=$pair timeout 20m python -m torch.distributed.run --standalone --nproc_per_node 2 \
    scripts/pretrain_scratch.py train "${common[@]}" --ddp "$@" --out "$tmp/$name$r" >"$O/stdout.log" 2>&1
  local rc=$?
  echo "$rc" >"$O/rc.txt"
  echo "rc=$rc $name $r $(tail -n 1 "$O/stdout.log" | cut -c1-160)"
  cp "$tmp/$name$r/pretrain_log.jsonl" "$O/" 2>/dev/null
  rm -rf "${tmp:?}/$name$r"
}

round() {  # round ddp-pair overlap-pair
  local g
  (( $(date +%s) < last_start )) || { log "10:00Z reached; round $1 not run"; return 1; }
  for g in ${2//,/ } ${3//,/ }; do free "$g" || { log "GPU $g busy; round $1 not run"; return 1; }; done
  arm "$2" "$1" ddp & arm "$3" "$1" overlap --ddp-overlap &
  wait
  [[ $(cat "$out"/{ddp,overlap}/round"$1"/rc.txt) == $'0\n0' ]] || { log "round $1 failed"; return 1; }
}

log "GPUs ${gpus[*]}; starting"
round 1 "${gpus[0]},${gpus[1]}" "${gpus[2]},${gpus[3]}" && round 2 "${gpus[2]},${gpus[3]}" "${gpus[0]},${gpus[1]}"
log done
