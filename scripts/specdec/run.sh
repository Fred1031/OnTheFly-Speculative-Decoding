#!/bin/bash
# Standard speculative decoding (specdec/): run one model pair, dataset and mode,
# sweeping the window size (--gamma for sps/usps, maximum window size for the adaptive modes).
#
# Usage: bash scripts/specdec/run.sh <pair> <dataset> <mode> [extra arguments]
#   <pair>:    llama2-70b-7b | llama2-70b-13b | bloom-7b1-560m | bloom-7b1-1b1 |
#              opt-13b-125m | dolly-12b-3b | qwen2.5-7b-0.5b
#   <dataset>: finance-alpaca | openai_humaneval | gsm8k | xsum | all
#   <mode>:    ars | sps | usps | dsps | dhsps | rl | schedule | all
#   Extra arguments are passed to every run, e.g. -w 6 -a 0.98, --temperature 1.0 or -q8.
#   GAMMAS overrides the sweep (default "1 2 3 4 5 6 7 8"), e.g. GAMMAS="5 6 7 8".
set -e
source "$(dirname "$0")/models.sh"
usage="usage: run.sh <pair> <dataset> <mode> [extra arguments]"
set_pair "${1:?$usage}"
dataset=${2:?$usage}
mode=${3:?$usage}
shift 3
gammas=${GAMMAS:-"1 2 3 4 5 6 7 8"}

if [ "$mode" = all ]; then
    modes="ars sps usps dsps dhsps rl schedule"
else
    modes=$mode
fi

for m in $modes; do
    if [ "$m" = ars ]; then
        python -m specdec.run --target-model $target --draft-model $draft \
            --dataset $dataset --mode ars "$@"
        continue
    fi
    for g in $gammas; do
        python -m specdec.run --target-model $target --draft-model $draft \
            --dataset $dataset --mode $m --gamma $g "$@"
    done
done
