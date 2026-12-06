#!/bin/bash
# Methods 2-4 on EAGLE-2: finite-state machine (--mode dsps), finite-state machine with a
# token cache (--mode dhsps) and Q-learning (--mode rl).
#
# Usage: bash scripts/eagle/run_adaptive_variants.sh <model> [bench]
#   <model>: vicuna-7b | llama2-7b | llama2-13b | llama2-70b | llama3-8b | llama3-70b
set -e
source "$(dirname "$0")/models.sh"
set_model "${1:?usage: run_adaptive_variants.sh <model> [bench]}"
bench=${2:-mt_bench}

for mode in dsps dhsps rl; do
    for depth in 4 5 6 7; do
        python -m $spec --ea-model-path $draft --base-model-path $target --bench-name $bench \
            --mode $mode --depth $depth
    done
done
