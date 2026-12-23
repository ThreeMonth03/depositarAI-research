# shellcheck shell=bash
# Sourced by the jobs on the training machine. embedding/search.py starts a job
# detached in a new folder, and reads "start" and "exit" (code and time) there.
set -euo pipefail
umask 077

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

export PYTHONPATH=${code:?} HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
