#!/usr/bin/env bash
# 3D bilevel (JFB, the stages of TRAINING_PLAN) from the fitted alpha/scale of lanza_3d.sh. Extra flags pass
# through: --resume True goes on with an interrupted run (the first one, with white noise and no border cubes: --noise blind --sigma_min 10 --sigma_max 40 --border_fraction 0 too). One run per GPU: waits until the GPU given as $1 is free.
#
#   systemd-run --user --unit tdv3d-bilevel -p WorkingDirectory=$PWD lanzadores/lanza_3d_bilevel.sh 0
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p resultados/logs
GPU=${1:-0}
shift || true
CPUS=$([ "$GPU" = 0 ] && echo 0-15 || echo 16-31)
while [ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 120; done
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$PWD
taskset -c "$CPUS" .venv/bin/python training_bilevel.py --problem Denoising3D --load_parameter_fitting True "$@" \
    < /dev/null >> resultados/logs/salida_3d_bilevel.log 2>&1
rc=$?
echo "$(date -Is) bilevel 3d ended (exit $rc)" >> resultados/logs/lanza_3d.log
