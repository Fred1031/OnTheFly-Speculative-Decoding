"""Benchmark speculative decoding with a draft model and on-the-fly window-size adaptation.

Example:
    python -m specdec.run --target-model bigscience/bloom-7b1 --draft-model bigscience/bloom-560m \
        --dataset gsm8k --mode schedule --max-gamma 8
"""

import argparse
import torch

from .benchmark import benchmark, MODE_NAME, DATASETS

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

ALL_MODES = ["ars", "sps", "usps", "dsps", "dhsps", "rl", "schedule"]
ALL_DATASETS = ["openai_humaneval", "xsum", "gsm8k", "finance-alpaca"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target-model", type=str, default="facebook/opt-13b")
    parser.add_argument("--draft-model", type=str, default="facebook/opt-125m")
    parser.add_argument(
        "--dataset", type=str, default="openai_humaneval",
        help=f"one of {', '.join(DATASETS)}, or 'all'",
    )
    parser.add_argument(
        "--mode", type=str, default="sps",
        help=f"one of {', '.join(MODE_NAME)}, or 'all'",
    )
    parser.add_argument("--gamma", "-g", type=int, default=4,
                        help="window size of sps/usps; default maximum window size of the adaptive modes")
    parser.add_argument("--max-gamma", type=int, default=None,
                        help="maximum window size of dsps/dhsps/rl/schedule (default: --gamma)")
    parser.add_argument("--context-window-length", "-w", type=int, default=7,
                        help="history length h of --mode schedule")
    parser.add_argument("--truncated-accuracy", "-a", type=float, default=0.8,
                        help="Acc_max of --mode schedule")
    parser.add_argument("--temperature", "-t", type=float, default=0.0)
    parser.add_argument("--n-tokens-to-generate", "-N", type=int, default=None,
                        help="tokens per prompt (default: per dataset)")
    parser.add_argument("--samples", type=int, default=25, help="number of prompts per dataset")
    parser.add_argument("--flash-attention", "-fa", default=False, action="store_true")
    parser.add_argument("--use-4bitq", "-q4", default=False, action="store_true")
    parser.add_argument("--use-8bitq", "-q8", default=False, action="store_true")
    args = parser.parse_args()

    datasets = ALL_DATASETS if args.dataset == "all" else [args.dataset]
    modes = ALL_MODES if args.mode == "all" else [args.mode]

    for dataset in datasets:
        for mode in modes:
            if mode not in MODE_NAME:
                parser.error(f"unknown mode: {mode}")
            with torch.no_grad():
                benchmark(
                    args.draft_model,
                    args.target_model,
                    dataset,
                    gamma=args.gamma,
                    max_gamma=args.max_gamma,
                    temperature=args.temperature,
                    n_tokens_to_generate=args.n_tokens_to_generate,
                    mode=mode,
                    samples=args.samples,
                    context_window_length=args.context_window_length,
                    truncated_accuracy=args.truncated_accuracy,
                    use_fa=args.flash_attention,
                    use_4bit=args.use_4bitq,
                    use_8bit=args.use_8bitq,
                )


if __name__ == "__main__":
    main()
