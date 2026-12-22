#!/usr/bin/env bash
# One run on the training machine: fit, then encode the catalog.
# embedding/search.py starts it, detached, in a new folder that holds recipe.toml.
# It leaves "start", "exit" (code and time), fit.log, the weights and the vectors.
set -euo pipefail
umask 077
code=$1 pairs=$2 base=$3 documents=$4 python=$5
shift 5

finish() {
    printf '%s %s\n' "$?" "$(date +%s)" > exit.tmp
    mv exit.tmp exit
}
trap finish EXIT
# Other work may use the card without the lock. Waiting isn't GPU time.
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; do
    sleep 60
done
date +%s > start

export PYTHONPATH=$code HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir weights
"$python" -B -m embedding.train "$pairs" "$base" weights --config recipe.toml
for epoch in "$@"; do
    weights=weights/epoch-$epoch.safetensors
    if [[ $epoch == base ]]; then
        weights=$base/model.safetensors
    fi
    "$python" -B -m embedding.encode \
        "$documents" "$weights" "$base" "documents-$epoch.npy" --device cuda
done
