#!/usr/bin/env bash
# Run in a private research GPU directory containing the staged public assets.
set -euo pipefail
umask 077
arm=${1:?arm required}
pairs=${2:?training file required}
config=${3:?training recipe required}
[[ $arm =~ ^[A-Z]$ && $arm != A ]]
runtime=${RESEARCH_RUNTIME:?CUDA Python environment required}
base=${RESEARCH_BASE:?FP32 model directory required}
llama=${RESEARCH_LLAMA:?llama.cpp binary directory required}
python="$runtime/bin/python"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0

mkdir "$arm" "$arm/run"
"$python" -B -m embedding.train "$pairs" "$base" "$arm/run" --config "$config"
export OMP_NUM_THREADS=4
for epoch in 1 2; do
    model="$arm/epoch-$epoch-export"
    mkdir "$model"
    for file in config.json tokenizer.json tokenizer_config.json; do
        ln -s "$(realpath "$base/$file")" "$model/$file"
    done
    for file in tokenizer.model config_sentence_transformers.json 1_Pooling 2_Normalize modules.json; do
        ln -s "$(realpath "$file")" "$model/$file"
    done
    ln -s "../run/epoch-$epoch.safetensors" "$model/model.safetensors"
    weights="$arm/$arm$epoch-q8.gguf"
    CUDA_VISIBLE_DEVICES='' "$python" -B -m embedding.export convert-source "$model" "$model/text-f32.gguf" > "$model/conversion.log" 2>&1
    CUDA_VISIBLE_DEVICES='' "$llama/llama-quantize" "$model/text-f32.gguf" "$weights" Q8_0 4 > "$model/quantize.log" 2>&1
    "$python" -B -m embedding.retrieve gpu public-documents.json.gz "$weights" "$base/tokenizer.json" "$arm/$arm$epoch-docs.npy" --batch 16 --port 38868 --server "$llama/llama-server"
done
