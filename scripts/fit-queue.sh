#!/usr/bin/env bash
# Run the fits of a queue on the training machine, one after another.
# embedding/fit_queue.py starts it in the folder of the runs. The folder of the
# queue has fits.txt with their names in order, the start command of each fit,
# and files.sha256 with all files that they read.
set -euo pipefail
umask 077
queue=$1
exec >> "$queue/output" 2>&1
exec 8> "$queue/lock"
flock -n 8 || { echo "the queue already runs"; exit 1; }

say() {
    echo "$(date -u +%FT%TZ) $*" >> "$queue/log"
}

failed=0
mapfile -t fits < "$queue/fits.txt"
for fit in "${fits[@]}"; do
    # The search may have started it, or a power cut may have ended it.
    if [[ ! -e $fit/start ]] && flock -n "$fit/lock" true; then
        if ! sha256sum --check --quiet "$queue/files.sha256" >> "$queue/log" 2>&1; then
            say "stopped: a file isn't the registered one"
            exit 1
        fi
        # A fit leaves 3.5 GB until the search has collected it.
        if [[ $(df --output=avail -BG . | tail -n 1 | tr -dc 0-9) -lt 8 ]]; then
            say "stopped: less than 8 GB are free"
            exit 1
        fi
        # This fails if the search starts the same fit at this moment.
        if bash "$queue/$fit.sh" 8>&-; then
            say "started $fit"
        fi
    fi
    # The fit holds this lock until its end.
    flock "$fit/lock" true
    code=$(cut -d ' ' -f 1 "$fit/exit" 2> /dev/null) || code=lost
    say "ended $fit $code"
    if [[ $code == 0 ]]; then
        failed=0
    elif [[ $((failed += 1)) == 2 ]]; then
        say "stopped: two failures in a row"
        exit 1
    fi
done
say "finished"
