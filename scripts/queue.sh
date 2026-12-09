#!/usr/bin/env bash
# Run several finetune.py grids one after another (GPU time-slicing between processes is
# far slower than running them in sequence). Usage: scripts/queue.sh <logname> <args...> -- <args...> -- ...
set -uo pipefail
cd "$(dirname "$0")/.."
log="runs/logs/$1.log"; shift
mkdir -p runs/logs
args=()
flush() {
  if ((${#args[@]})); then
    echo ">>> finetune.py ${args[*]}" >> "$log"
    .venv/bin/python scripts/finetune.py --skip-existing "${args[@]}" 2>&1 \
      | grep --line-buffered -v "transformers\]\|Fetching\|it/s\]" >> "$log"
  fi
  args=()
}
for a in "$@"; do
  if [[ "$a" == "--" ]]; then flush; else args+=("$a"); fi
done
flush
echo ">>> done" >> "$log"
