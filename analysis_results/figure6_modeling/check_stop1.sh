#!/usr/bin/env bash
# Run with bash from any directory.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/outputs"
shopt -s nullglob
case "${1:-}" in
    ""|--once) ;;
    *) printf 'Usage: bash %s [--once]\n' "$0" >&2; exit 2 ;;
esac

check() {
    local file
    local -a task2=("$root"/task2/shards/[0-9][0-9][0-9][0-9].npz)
    local -a stage2=("$root"/stage2_r1/shards/[0-9][0-9][0-9][0-9].npz)
    printf 'Task 2 fits: %d/586. Older CN calibration: %d/586.\n' "${#task2[@]}" "${#stage2[@]}"
    for file in task2/model_mll.csv task2/delta_mll.csv task2/calibration.csv \
                task2/run_metadata.json stage2_r1/calibration.csv stage2_r1/run_metadata.json; do
        if [[ ! -s "$root/$file" ]]; then
            printf 'Stop point 1 is pending. Waiting for %s.\n' "$file"
            return 1
        fi
    done
}

while ! check; do
    [[ "${1:-}" == "--once" ]] && exit 0
    sleep 60
done
printf '\aStop point 1 is ready. Tell Codex to report the results.\n'
