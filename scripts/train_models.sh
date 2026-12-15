#! /bin/bash
# Run every config in configs/ back to back, then shut down the VM.

# Usage, from anywhere:
#     nohup bash scripts/train_models.sh > train_all.log 2>&1 &

set -euo pipefail

# Run from the repository root, so `python -m src.main` works
cd "$(dirname "$0")/.."

configs=(configs/*.yaml)
echo "Found ${#configs[@]} configs:"
printf '  %s\n' "${configs[@]}"

run_all() {
    for config in "${configs[@]}"; do
        echo "=== $(date '+%F %T') Starting $config"
        python -m src.main --config "$config" || return 1
        echo ""
    done
}

run_all; sudo shutdown -h now
