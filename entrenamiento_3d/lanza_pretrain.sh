#!/usr/bin/env bash
# 3D Tweedie pretraining (plan r2: 50 000 steps, lr 5e-4 -> 1e-4, scale_init 1, bf16, blind noise of
# training_bilevel.py) over 48^3 cubes of every training volume (30 % across the edge of the brain), then the alpha/scale fitting (IFT, 225 steps
# of 8 cubes), and then the bilevel in the same process. Extra flags pass through, e.g. --load_pretrain True to fit
# an existing Tweedie. One run per GPU: waits until the GPU given as $1 is free.
#
#   systemd-run --user --unit tdv3d-pretrain -p WorkingDirectory=$PWD entrenamiento_3d/lanza_pretrain.sh 0
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p resultados/logs
GPU=${1:-0}
shift || true
CPUS=$([ "$GPU" = 0 ] && echo 0-15 || echo 16-31)
while [ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 120; done
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$PWD
taskset -c "$CPUS" .venv/bin/python training_bilevel.py --problem Denoising3D "$@" \
    < /dev/null > resultados/logs/salida_3d_pretrain.log 2>&1
rc=$?
echo "$(date -Is) pretrain + fitting 3d ended (exit $rc)" >> resultados/logs/lanza_3d.log
