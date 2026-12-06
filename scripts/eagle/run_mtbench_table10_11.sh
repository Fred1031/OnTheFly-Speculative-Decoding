#!/bin/bash
# Table 10 / Table 11 (MT-Bench): EAGLE-2 with a fixed tree depth (--mode sps) and
# on-the-fly tree-depth selection (--mode schedule) for one model pair, over several depths.
#
# Usage: bash scripts/eagle/run_mtbench_table10_11.sh <model> [extra arguments]
#   <model>: vicuna-7b | llama2-7b | llama2-13b | llama2-70b | llama3-8b | llama3-70b
#   Extra arguments are passed to every run, e.g. --detailed-latency for Table 11.
set -e
source "$(dirname "$0")/models.sh"
set_model "${1:?usage: run_mtbench_table10_11.sh <model> [extra arguments]}"
shift

# Method 1 history length h and Acc_max: set with -w / -a in the LLaMA-2 script;
# the Vicuna and LLaMA-3 scripts use h = 7 and Acc_max = 0.9.
schedule_args=""
if [ "$family" = llama2chat ]; then
    schedule_args="-w 5 -a 0.98"
fi

for depth in 4 5 6 7 8 9; do
    python -m $spec --ea-model-path $draft --base-model-path $target --bench-name mt_bench \
        --mode sps --depth $depth "$@"
    python -m $spec --ea-model-path $draft --base-model-path $target --bench-name mt_bench \
        --mode schedule --depth $depth $schedule_args "$@"
done
