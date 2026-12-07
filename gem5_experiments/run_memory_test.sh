#!/usr/bin/env bash

set -euo pipefail

if [[ -z "${GEM5_ROOT:-}" ]]; then
    echo "Set GEM5_ROOT to the Gem5 checkout first." >&2
    exit 1
fi

profile="${1:-attention}"
output_dir="${2:-gem5_out/${profile}-8cores}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$output_dir"
exec "$GEM5_ROOT/build/X86/gem5.opt" \
    -d "$output_dir" \
    "$script_dir/memory_traffic.py" \
    --profile "$profile"
