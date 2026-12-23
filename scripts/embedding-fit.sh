#!/usr/bin/env bash
# One run on the training machine: fit, then encode the catalog.
# Its folder holds recipe.toml, and gets the weights and the vectors.
code=$1 pairs=$2 base=$3 documents=$4 python=$5
shift 5
# shellcheck source=scripts/gpu-job.sh
source "$code/scripts/gpu-job.sh"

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
