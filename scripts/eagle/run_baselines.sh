#!/bin/bash
# Autoregressive decoding (no speculation) for the "ARS" columns.
#
# Usage: bash scripts/eagle/run_baselines.sh <model> [bench]
#   <model>: vicuna-7b | llama2-7b | llama2-13b | llama2-70b | llama3-8b | llama3-70b
#   [bench]: mt_bench (default), humaneval, gsm8k, alpaca
set -e
source "$(dirname "$0")/models.sh"
set_model "${1:?usage: run_baselines.sh <model> [bench]}"
bench=${2:-mt_bench}

python -m $base --ea-model-path $draft --base-model-path $target --bench-name $bench
