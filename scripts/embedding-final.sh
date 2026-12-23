#!/usr/bin/env bash
# Stage 4 on the training machine: 8-bit models, and vectors of public texts.
# Its folder holds the texts and jobs.txt, which has a model, its source and its
# texts in each line. It gets a link for each model to the folder of its files.
code=$1 work=$2 python=$3 base=$4 converter=$5 llama=$6 name=$7
# shellcheck source=scripts/gpu-job.sh
source "$code/scripts/gpu-job.sh"

mkdir converter llama
tar -xf "$converter" -C converter --strip-components 1
tar -xf "$llama" -C llama --strip-components 1
# llama-server needs the CUDA libraries that come with PyTorch.
packages=$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
LD_LIBRARY_PATH=$(find "$packages/nvidia" -name lib -type d -printf '%p:')
export LD_LIBRARY_PATH

export_model() {
    local file
    mkdir export
    # A README or a chat template would only add text to the file.
    for file in config.json tokenizer.json tokenizer_config.json \
        tokenizer.model config_sentence_transformers.json modules.json \
        1_Pooling 2_Normalize; do
        ln -s "$base/$file" "export/$file"
    done
    ln -s "$1" export/model.safetensors
    CUDA_VISIBLE_DEVICES='' "$python" -B -m embedding.export \
        converter export export/f32.gguf --name "$name"
    llama/llama-quantize export/f32.gguf export/q8.gguf Q8_0 2
    mv export/q8.gguf "$2"
    rm -r export
}

while read -r -u 3 model source texts; do
    files=()
    for text in $texts; do
        files+=("$text.json")
    done
    # The name of a folder is the hash of every file that can change what is in
    # it. So a file that exists there is the right one, also from an older job.
    key=$(find -L "$source" "$base" "$converter" "$llama" "${files[@]}" \
        -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum)
    made=$work/${key:0:16}
    mkdir -p "$made"
    ln -s "$made" "$model"
    weights=$source
    if [[ $source == *.safetensors ]]; then
        weights=$made/model.gguf
        [[ -e $weights ]] || export_model "$source" "$weights"
    fi
    for text in $texts; do
        # documents-larger has the prompts of that encoder. pairs_96 has texts
        # of training pairs that the fine-tuning cuts after 96 tokens.
        vectors=$made/${text%-*}
        if [[ -e $vectors.receipt.jsonl && -e $vectors.npy ]]; then
            continue
        fi
        rm -f "$vectors.npy"
        if [[ $model == *-fp32 ]]; then
            other=(--baseline "${model%%-*}")
            if [[ $model == base-* ]]; then
                other=(--limit "${text#pairs_}")
            fi
            "$python" -B -m embedding.encode "$text.json" \
                "$source/model.safetensors" "$source" "$vectors.npy" \
                --device cuda "${other[@]}"
        else
            "$python" -B -m embedding.retrieve gpu "$text.json" \
                "$weights" "$base/tokenizer.json" "$vectors.npy" \
                --batch 16 --port 38868 --server llama/llama-server
        fi
    done
done 3< jobs.txt
