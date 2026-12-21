#!/bin/bash
# Delete vLLM compile-cache entries that nothing has read or written for 14 days; vLLM rebuilds an entry when a run
# needs it again (a minute or two of compile at warm-up). Every distinct vLLM config (max_len, model, flags, vLLM
# version) makes its own entry of ~600-1,800 files, and the screens have used 254 configs since September, so without
# this the cache only grows. Added 2026-12-02 by the supervisor after Engaging home reached 557k of its 1.0M-file
# limit, 356k of them here.
#   prune_vllm_cache.sh          prune now
#   prune_vllm_cache.sh daily    prune only if the last prune is over 23 h old (start_agent.sh calls this)
# Log: ~/.cache/vllm/prune.log. PRUNE_DAYS changes the 14.
set -u
V=$HOME/.cache/vllm; C=$V/torch_compile_cache; DAYS=${PRUNE_DAYS:-14}
[[ -d $C ]] || exit 0
[[ ${1:-} == daily && -n $(find "$V/.last_prune" -mmin -1380 2>/dev/null) ]] && exit 0
exec 9>"$V/.prune.lock"; flock -n 9 || exit 0
touch "$V/.last_prune"
now=$(date +%s); n=0; f=0
for e in "$C"/[0-9a-f]* "$C"/torch_aot_compile/*; do
  [[ -d $e ]] || continue
  last=$(find "$e" -type f -printf '%T@\n%A@\n' 2>/dev/null | sort -n | tail -1); last=${last%.*}  # files only: listing a folder refreshes its atime
  [[ -n $last ]] || continue
  if (( now - last > DAYS * 86400 )); then
    k=$(find "$e" -type f | wc -l); rm -rf -- "$e"; n=$((n + 1)); f=$((f + k))
  fi
done
echo "$(date '+%F %T') $(hostname -s): pruned $n entries ($f files) unused for $DAYS days" >> "$V/prune.log"
