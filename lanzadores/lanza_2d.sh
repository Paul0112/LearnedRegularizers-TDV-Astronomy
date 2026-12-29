#!/usr/bin/env bash
# The three final 2D checkpoints, in series on GPU 0 / CPUs 0-15,
# with the training plan of training_bilevel.py (TRAINING_PLAN; white noise: --noise blind):
#   ciego_a: sigma uniform in [15, 35]/255 (the noise the denoiser sees in the ADMM, 13-37/255);
#   ciego_b: sigma uniform in [10, 40]/255 (a wider reference);
#   fijo:    the authors' fixed noise, with its own Tweedie (same pipeline).
# Validation at sigma 15/25/35 in every phase and for the three.
#
#   systemd-run --user --unit tdv-final-gpu0 -p WorkingDirectory=$PWD lanzadores/lanza_2d.sh
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p resultados/logs
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
.venv/bin/python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no GPU"; exit 1; }
corre() {  # name, flags
    local n=$1; shift
    taskset -c 0-15 .venv/bin/python training_bilevel.py "$@" < /dev/null > "resultados/logs/salida_2d_$n.log" 2>&1
    local rc=$?
    echo "$(date -Is) $n ended (exit $rc)"
}
corre ciego_a --noise blind --sigma_min 15 --sigma_max 35
corre ciego_b --noise blind
corre fijo --noise fixed
