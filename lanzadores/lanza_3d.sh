#!/usr/bin/env bash
# The whole 3D training, in one process: Tweedie (50 000 steps), alpha/scale fitting (5 epochs) and bilevel (50 epochs),
# with the values of TRAINING_PLAN and the default noise (zones, 15-50). Extra flags pass through, e.g. --sigma_min 10
# --sigma_max 40. One run per GPU: waits until the GPU given as $1 is free.
#
#   systemd-run --user --unit tdv3d -p WorkingDirectory=$PWD lanzadores/lanza_3d.sh 0
#
# If it is cut, the same flags plus: --load_pretrain True (the Tweedie was done), or lanza_3d_bilevel.sh (the fitting was
# done), with --resume True if the bilevel had started. Log: resultados/logs/salida_3d.log
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p resultados/logs
GPU=${1:-0}
shift || true
CPUS=$([ "$GPU" = 0 ] && echo 0-15 || echo 16-31)
while [ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 120; done
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$PWD
.venv/bin/python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no GPU"; exit 1; }
taskset -c "$CPUS" .venv/bin/python training_bilevel.py --problem Denoising3D "$@" \
    < /dev/null >> resultados/logs/salida_3d.log 2>&1
rc=$?
echo "$(date -Is) 3d ended (exit $rc)" >> resultados/logs/lanza_3d.log
exit $rc
