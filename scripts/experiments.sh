#!/usr/bin/env bash
# Every experiment of the whitepaper, in order. Each stage skips work that already exists,
# so the script can be re-run after an interruption. Logs go to runs/logs/.
#
#   scripts/experiments.sh            # all stages
#   STAGES="recon200 main" scripts/experiments.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=runs/logs
mkdir -p "$LOG" results/reconstruction
filter() { grep --line-buffered -v "transformers\]\|Fetching\|it/s\]"; }
STAGES=${STAGES:-"sweep precision recon200 main-cheap main-latent recon1b latent-top1 recon3b"}

for stage in $STAGES; do
  echo ">>> $(date -Is) $stage" >> "$LOG/experiments.log"
  case $stage in
    sweep)
      $PY scripts/finetune.py --skip-existing --n-train 100 --seed 0 --out runs/sweep --grid '[
        {"method":"zeroshot"},
        {"method":"weights","lr":2e-4},{"method":"weights","lr":5e-4},{"method":"weights","lr":1e-3},{"method":"weights","lr":3e-3},
        {"method":"lora","lr":2e-4},{"method":"lora","lr":5e-4},{"method":"lora","lr":1e-3},
        {"method":"full","lr":5e-4,"encoder_lr":1e-5,"tag":"enc1e-5"},{"method":"full","lr":5e-4,"encoder_lr":3e-5,"tag":"enc3e-5"},
        {"method":"latent","lr":1e-3},{"method":"latent","lr":3e-3},{"method":"latent","lr":1e-2},{"method":"latent","lr":3e-2}]' 2>&1 | filter >> "$LOG/sweep.log" ;;
    precision)
      [[ -f results/precision.json ]] || $PY scripts/precision.py --out results/precision.json 2>&1 | filter >> "$LOG/precision.log" ;;
    recon200)
      [[ -f results/reconstruction/theta-200M__gliner2.5-small-v1.json ]] || \
        $PY scripts/reconstruct.py --theta weightspacelabs/theta-200M 2>&1 | filter >> "$LOG/recon.log" ;;
    recon1b)
      [[ -f results/reconstruction/theta-1B__gliner2.5-small-v1.json ]] || \
        $PY scripts/reconstruct.py --theta weightspacelabs/theta-1B 2>&1 | filter >> "$LOG/recon.log" ;;
    recon3b)
      [[ -f results/reconstruction/theta-3B__gliner2.5-small-v1.json ]] || \
        $PY scripts/reconstruct.py --theta weightspacelabs/theta-3B 2>&1 | filter >> "$LOG/recon.log" ;;
    main-cheap)   $PY scripts/run_main.py --stage cheap 2>&1 | filter >> "$LOG/main.log" ;;
    main-latent)  $PY scripts/run_main.py --stage latent 2>&1 | filter >> "$LOG/main.log" ;;
    latent-top1)  $PY scripts/run_main.py --stage latent-top1 2>&1 | filter >> "$LOG/main.log" ;;
  esac
done
echo ">>> $(date -Is) all done" >> "$LOG/experiments.log"
