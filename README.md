# On-the-Fly Adaptation of Speculative Decoding

This repository contains the code of our ACL 2025 paper:

> **A Drop-In Solution for On-the-Fly Adaptation of Speculative Decoding in Large Language Models**<br>
> Jiesong Liu, Brian Park, Xipeng Shen<br>
> North Carolina State University<br>
> *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 2025<br>
> [Paper](https://aclanthology.org/2025.acl-long.482/)

## Overview

Speculative decoding drafts γ tokens with a cheap draft model and verifies them in one forward
pass of the target model. The best window size γ depends on the task, the model pair, the
hardware and the text being generated. On-the-fly adaptation chooses γ at every step from
measurements collected during decoding, so it needs no offline profiling or training and can
be dropped into an existing decoder.

The repository has two parts:

- **`specdec/`** implements the adaptation for speculative decoding with a separate draft
  model (Section 6 and Appendix D of the paper: Tables 1, 3, 7, 9, 12 and Figures 3, 5, 6).
- **`eagle/`** implements it on [EAGLE-2](https://github.com/SafeAILab/EAGLE), a tree-based
  speculative decoder, where γ is the depth of the draft tree (Appendix D.5: Tables 10, 11).

## Method

**Method 1: analytical model (`--mode schedule`).** Before each speculation step, choose the
window size that maximizes the expected number of accepted tokens per unit time:

```
γ* = argmax_γ  (1 − β^(γ+1)) / ((1 − β) · (γ·a_q + b_p(γ)))
```

where a_q is the drafting latency per token, b_p(γ) the verification latency and β the
single-token acceptance probability. The latencies are measured over the most recent steps,
and β is the maximum-likelihood estimate over the last h speculation steps,

```
β̂ = Σ_j V_j / (Σ_j V_j + Σ_j 1[V_j < γ_j])
```

where V_j is the number of tokens accepted in step j. β̂ is capped at Acc_max (e.g. 0.98).

- In `specdec/sampling.py` (`window_scheduler`), `â` is the mean drafting time per token and
  `b̂` the mean verification time over the last h steps, and the next window size is the
  `s ∈ [1, γ_max]` that maximizes `(1 − r^s) / (1 − r) / (s·â + b̂)`, with `r` the capped
  acceptance estimate. Once the sequence is longer than 200 tokens and drafting a token takes
  longer than a verification step, drafting is switched off (γ = 0).
- In `eagle/model/ea_model.py` (`EaModel.window_scheduler`), the drafting time of the draft
  tree is fitted as `â·depth + ĉ` by least squares over the last h steps, `b̂` is the mean time
  of the verification step, and the next tree depth is the `s ∈ [4, γ_max]` that maximizes
  `(1 − r^s) / (1 − r) / (s·â + ĉ + b̂)`.

**Method 2: finite-state machine (`--mode dsps`).** Like a saturating counter in branch
prediction: γ decreases by one after a rejection and increases by one when the whole window
is accepted, up to γ_max.

**Method 3: finite-state machine with a token cache (`--mode dhsps`).** A cache holds the
prompt tokens and the accepted tokens; γ grows when drafted or accepted tokens are found in the
cache and shrinks otherwise. This suits tasks whose output repeats its context, such as
question answering and code completion.

**Method 4: Q-learning (`--mode rl`).** A tabular Q-learning agent (ε-greedy, ε = 0.1) uses
the current γ as its state. In `specdec/` its actions change γ by −1, 0 or +1 and the reward
is +1 for a fully accepted window and −1 otherwise; in `eagle/` its action sets the next depth
in `[1, γ_max]` and the reward is the number of accepted tokens divided by the depth.

## Repository structure

```
specdec/                           speculative decoding with a separate draft model
  run.py                           command-line entry point (python -m specdec.run)
  benchmark.py                     datasets, prompts, per-run CSV logs
  sampling.py                      autoregressive and speculative sampling, Methods 1-4
  kvcache.py                       KV-cache wrapper with rollback
  inference.py, utils.py           per-prompt reporting, device and model loading
  predictor.py                     Q-learning agent (Method 4)
  summarize.py                     table of the CSV logs (python -m specdec.summarize)
eagle/                             on-the-fly adaptation on EAGLE-2
  model/ea_model.py                EaModel: EAGLE-2 decoding and Methods 1-4
  model/ea_model_detailed_analysis.py   EaModel with per-call latency recording
  model/cnets.py, model/utils.py   EAGLE draft head, draft-tree construction, verification
  model/modeling_*_kv.py, ...      target models with KV cache and supporting code from EAGLE
  evaluation/gen_ea_answer_*.py    speculative decoding runs on MT-Bench and other question sets
  evaluation/gen_baseline_answer_*.py   autoregressive baselines
  evaluation/speed.py              throughput ratio of two answer files
  data/mt_bench/question.jsonl     MT-Bench questions
  example.py                       minimal EAGLE-2 generation example
scripts/specdec/                   experiment scripts for specdec/ (models.sh lists the model pairs)
scripts/eagle/                     experiment scripts for eagle/ (models.sh lists the model pairs)
tests/                             CPU test of the EAGLE-2 depth selection
```

## Installation

The two parts pin different library versions; use one environment per part.

```bash
pip install -r specdec/requirements.txt   # PyTorch 2.2.1, Transformers 4.38.2, Datasets
pip install -r eagle/requirements.txt     # PyTorch 2.0.1, Transformers 4.36.2, FastChat (as in EAGLE)
```

The experiments run on CUDA GPUs. Models and datasets are downloaded from the Hugging Face
Hub on first use; the Llama 2 and Llama 3 checkpoints require accepting Meta's license on the
Hub. `bitsandbytes` is needed only for the 8-/4-bit options of `specdec/` and `flash-attn` only
for `-fa`. Run all commands from the repository root.

## Usage

### `specdec/`: speculative decoding with a draft model

```bash
python -m specdec.run --target-model bigscience/bloom-7b1 --draft-model bigscience/bloom-560m \
    --dataset gsm8k --mode schedule --max-gamma 8 -w 6 -a 0.98
```

| `--mode`   | Decoding |
|------------|----------|
| `ars`      | autoregressive decoding with the target model |
| `sps`      | speculative decoding with a fixed window size `--gamma` |
| `usps`     | upper bound: speculative decoding that accepts every draft token |
| `dsps`     | Method 2, γ in `[0, --max-gamma]` |
| `dhsps`    | Method 3, γ in `[1, --max-gamma]` |
| `rl`       | Method 4, γ in `[1, --max-gamma]` |
| `schedule` | Method 1, γ in `[1, --max-gamma]` |

| Argument | Meaning | Default |
|----------|---------|---------|
| `--target-model`, `--draft-model` | Hugging Face model IDs or local paths | `facebook/opt-13b`, `facebook/opt-125m` |
| `--dataset` | `finance-alpaca`, `openai_humaneval`, `gsm8k`, `xsum`, or `all` | `openai_humaneval` |
| `--mode` | decoding method (table above), or `all` | `sps` |
| `-g`, `--gamma` | window size of `sps`/`usps` | 4 |
| `--max-gamma` | largest window size of the adaptive modes | `--gamma` |
| `-w`, `--context-window-length` | history length h of Method 1 | 7 |
| `-a`, `--truncated-accuracy` | Acc_max of Method 1 | 0.8 |
| `-t`, `--temperature` | sampling temperature | 0.0 |
| `-N`, `--n-tokens-to-generate` | tokens generated per prompt | per dataset (below) |
| `--samples` | prompts per dataset (the first ones of the split) | 25 |
| `-q8`, `-q4` | load the target model in 8-bit / 4-bit (bitsandbytes) | off |
| `-fa` | FlashAttention-2 for the target model | off |

| `--dataset` | Hugging Face dataset | Prompts from | Tokens per prompt |
|-------------|----------------------|--------------|-------------------|
| `finance-alpaca` | `gbharti/finance-alpaca` | `train` instructions | 500 |
| `openai_humaneval` | `openai_humaneval` | `test` prompts | 150 |
| `gsm8k` | `gsm8k` (`main`) | `test` questions | 250 |
| `xsum` | `EdinburghNLP/xsum` | `test` documents | 50 |

Each prompt is wrapped in a task-specific system prompt (Table 5 of the paper) and the chat
format of the target model's organization (`PROMPT_STRUCTURES` in `specdec/benchmark.py`).
The target model runs in BF16 on GPUs that support it (FP16 otherwise, FP32 on CPU).

Each run writes one CSV row per prompt to
`logs/<mode>_<dataset>_d<draft>_t<target>_<device>_t<temperature>_g<γ>.csv` (`_w<h>_a<Acc_max>`
is added for `schedule`; `ars` logs omit the draft model and γ). The columns are token counts,
prefill/generation/total time and tokens per second, the acceptance rate and the
drafted/verified/discarded/accepted/resampled token counts; `schedule` adds the mean window
size. The averages are printed at the end of the run, and

```bash
python -m specdec.summarize            # one line per file in logs/
```

lists the mean throughput, acceptance rate and window size of every log.

`scripts/specdec/run.sh` runs a model pair from the paper over a range of window sizes:

```bash
bash scripts/specdec/run.sh <pair> <dataset> <mode> [extra arguments]
# <pair>: llama2-70b-7b llama2-70b-13b bloom-7b1-560m bloom-7b1-1b1 opt-13b-125m dolly-12b-3b qwen2.5-7b-0.5b
# γ (sps, usps) or γ_max (adaptive modes) runs over 1..8; set GAMMAS="5 6 7 8" to change the range.
```

### `eagle/`: on-the-fly adaptation on EAGLE-2

```bash
# EAGLE-2 with a fixed tree depth of 5
python -m eagle.evaluation.gen_ea_answer_llama2chat \
    --ea-model-path yuhuili/EAGLE-llama2-chat-7B --base-model-path meta-llama/Llama-2-7b-chat-hf \
    --bench-name mt_bench --mode sps --depth 5

# Method 1, depth in [4, 9], h = 5, Acc_max = 0.98
python -m eagle.evaluation.gen_ea_answer_llama2chat \
    --ea-model-path yuhuili/EAGLE-llama2-chat-7B --base-model-path meta-llama/Llama-2-7b-chat-hf \
    --bench-name mt_bench --mode schedule --depth 9 -w 5 -a 0.98
```

The scripts `eagle/evaluation/gen_ea_answer_{vicuna,llama2chat,llama3chat}.py` apply the chat
template of each model family and accept the same `--mode` values as `specdec/` (`sps`,
`schedule`, `dsps`, `dhsps`, `rl`), with `--depth` as the fixed or maximum tree depth.

| Argument | Meaning | Default |
|----------|---------|---------|
| `--ea-model-path`, `--base-model-path` | EAGLE draft head and target model | 7B/8B pair of the script's family |
| `--mode`, `--depth` | decoding method; `sps`: tree depth, other modes: maximum depth | `sps`, 5 |
| `-w`, `-a` | h and Acc_max of Method 1 (llama2chat script; the other scripts use 7 and 0.9) | 7, 0.8 |
| `--total-token`, `--top-k` | draft tokens kept after EAGLE-2 reranking; top-k per tree layer | 50 (llama2chat) or 60; 10 |
| `--temperature` | sampling temperature | 0.0, 1.0 (vicuna) |
| `--bench-name` | question set `eagle/data/<bench>/question.jsonl` | `mt_bench` |
| `--no-warmup` | skip the three warm-up generations | off |
| `--detailed-latency` | use `ea_model_detailed_analysis.py` and record per-call latencies | off |

Each run writes `<bench>/<mode>_<base-model>_<model-id>-temperature-<t>_d<depth>.jsonl`
(`_w<h>_a<Acc_max>` added for `schedule` in the llama2chat script) and appends
`<answer file>,<tokens/s>,<acceptance rate>` to `./buffer.txt`. With `--detailed-latency`,
`./buffer_detailed.txt` receives one row per generation call:
`sps|schedule, drafting time, verification time, [new tokens (schedule),] accepted tokens,
drafted tokens, speculation throughput, verification throughput`; speculation throughput is the
sum of tree depths over the drafting time, verification throughput the number of verification
steps over the verification time. In that module `window_scheduler` searches depths in
`[1, --depth]`, models the step time as `s·â + ĉ + s·b̂`, and uses Acc_max = 0.98 unless `-a`
is given. The autoregressive baselines are `eagle/evaluation/gen_baseline_answer_*.py`;
`eagle/evaluation/speed.py` computes their throughput (counting tokens with the tokenizer) and
its ratio to a speculative run. `python -m eagle.example` runs a single EAGLE-2 generation and
`python tests/test_eagle_window_scheduler.py` checks the depth selection on CPU.

The HumanEval, GSM8K and Alpaca question sets used by EAGLE can be added with

```bash
git clone https://github.com/SafeAILab/EAGLE.git /tmp/EAGLE
git -C /tmp/EAGLE checkout 18f45c61b4e08242f0030d23858e193da8e52575
cp -r /tmp/EAGLE/eagle/data/humaneval /tmp/EAGLE/eagle/data/gsm8k /tmp/EAGLE/eagle/data/alpaca eagle/data/
```

(these keep the licenses of their source datasets; Alpaca is CC BY-NC 4.0).

## Reproducing the results

### Speculative decoding with a draft model (`specdec/`)

Setup used by the scripts: the first 25 prompts of each dataset, greedy decoding
(temperature 0) and the tokens per prompt of the dataset table. The logs give the throughput
over prefill and generation (`total_tok_per_sec`) and over generation only
(`generate_tok_per_sec`). The paper's experiments ran on NVIDIA A100 80GB, V100 32GB and
RTX 4090 GPUs.

| Pair (`scripts/specdec/models.sh`) | Target | Draft |
|------|--------|-------|
| `llama2-70b-7b` | `meta-llama/Llama-2-70b-chat-hf` | `meta-llama/Llama-2-7b-chat-hf` |
| `llama2-70b-13b` | `meta-llama/Llama-2-70b-chat-hf` | `meta-llama/Llama-2-13b-chat-hf` |
| `bloom-7b1-560m` | `bigscience/bloom-7b1` | `bigscience/bloom-560m` |
| `bloom-7b1-1b1` | `bigscience/bloom-7b1` | `bigscience/bloom-1b1` |
| `opt-13b-125m` | `facebook/opt-13b` | `facebook/opt-125m` |
| `dolly-12b-3b` | `databricks/dolly-v2-12b` | `databricks/dolly-v2-3b` |
| `qwen2.5-7b-0.5b` | `Qwen/Qwen2.5-7B-Instruct` | `Qwen/Qwen2.5-0.5B-Instruct` |

- **Table 1** (throughput of Method 1 relative to speculative decoding, SPS, and to
  autoregressive decoding, ARS), per pair and dataset:

  ```bash
  bash scripts/specdec/run.sh opt-13b-125m gsm8k ars
  bash scripts/specdec/run.sh opt-13b-125m gsm8k sps
  bash scripts/specdec/run.sh opt-13b-125m gsm8k schedule
  python -m specdec.summarize
  ```

  SPS = throughput(`schedule`) / throughput(`sps`) − 1 and ARS = throughput(`schedule`) /
  throughput(`ars`).
- **Table 3** ("Ours": speedup over autoregressive decoding): `llama2-70b-7b` on A100 and
  `bloom-7b1-560m` on RTX 4090, datasets `finance-alpaca`, `openai_humaneval` and `gsm8k`,
  modes `ars` and `schedule`.
- **Figure 3** (all methods on OPT 13B/125M), **Figure 5** (BLOOM 7B/560M) and **Figure 6**
  (LLaMA-2 70B/7B): throughput and acceptance rate of every mode over γ (`sps`, `usps`) or
  γ_max (adaptive modes):

  ```bash
  bash scripts/specdec/run.sh opt-13b-125m all all
  ```

- **Table 7** (Qwen2.5 7B/0.5B) and **Table 9** (temperature 1): as Table 1 with the
  `qwen2.5-7b-0.5b` pair, or with `--temperature 1.0`.
- **Table 12** (history length h of Method 1, BLOOM 7B/560M):

  ```bash
  for h in 5 6 7; do GAMMAS="5 6 7 8" bash scripts/specdec/run.sh bloom-7b1-560m all schedule -w $h; done
  ```

The LLaMA-2 70B target needs about 140 GB in BF16; `-q8` and `-q4` load the target model
quantized with bitsandbytes.

### EAGLE-2 (`eagle/`)

Table 10 compares Method 1 (`schedule`) with EAGLE-2 (`sps`, SPS column) and with
autoregressive decoding (ARS column) on MT-Bench; Table 11 breaks the serving throughput down
into speculation and verification throughput and reports the acceptance rate.

| Target model | EAGLE draft head | `scripts/eagle/` name |
|--------------|------------------|-----------------------|
| `lmsys/Vicuna-7B-v1.3` | `yuhuili/EAGLE-Vicuna-7B-v1.3` | `vicuna-7b` |
| `meta-llama/Llama-2-7b-chat-hf` | `yuhuili/EAGLE-llama2-chat-7B` | `llama2-7b` |
| `meta-llama/Llama-2-13b-chat-hf` | `yuhuili/EAGLE-llama2-chat-13B` | `llama2-13b` |
| `meta-llama/Llama-2-70b-chat-hf` | `yuhuili/EAGLE-llama2-chat-70B` | `llama2-70b` |
| `meta-llama/Meta-Llama-3-70B-Instruct` | `yuhuili/EAGLE-LLaMA3-Instruct-70B` | `llama3-70b` |

```bash
bash scripts/eagle/run_mtbench_table10_11.sh llama2-7b                     # sps and schedule, depths 4-9
bash scripts/eagle/run_baselines.sh llama2-7b mt_bench                     # autoregressive baseline
bash scripts/eagle/run_mtbench_table10_11.sh llama2-7b --detailed-latency  # Table 11 breakdown
```

- SPS = throughput(`schedule`) / throughput(`sps`) − 1; ARS = throughput(`schedule`) /
  throughput(baseline). Speculative throughputs are the tokens/s values in `buffer.txt`;
  baseline throughputs come from `speed.py`. For Table 11, serving throughput and acceptance
  rate come from `buffer.txt`, speculation and verification throughput from
  `buffer_detailed.txt`.
- Questions: the speculative runs use the first 25 MT-Bench questions (llama3chat: the first
  10); the baselines use the first 25 (vicuna), questions 26-80 (llama2chat) and all 80
  (llama3chat).
- Decoding: greedy for the llama2chat and llama3chat speculative runs and the llama3chat
  baseline; temperature 1.0 for the vicuna runs and the llama2chat baseline (script defaults).
- Method 1: h = 5 and Acc_max = 0.98 for LLaMA-2 (`-w 5 -a 0.98`); h = 7 and Acc_max = 0.9
  for Vicuna and LLaMA-3. EAGLE-2 tree: `--top-k 10`; `--total-token 50` (LLaMA-2) or 60.
- Hardware: NVIDIA A100 80GB and RTX 4090; the 70B models run on two A100s.

The HumanEval, GSM8K and Alpaca results of Appendix D.5 use
`bash scripts/eagle/run_other_benchmarks.sh <model>` and
`bash scripts/eagle/run_baselines.sh <model> <bench>`; Methods 2-4 on EAGLE-2 use
`bash scripts/eagle/run_adaptive_variants.sh <model> [bench]`.

## Citation

```bibtex
@inproceedings{liu-etal-2025-drop,
  title     = {A Drop-In Solution for On-the-Fly Adaptation of Speculative Decoding in Large Language Models},
  author    = {Liu, Jiesong and Park, Brian and Shen, Xipeng},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2025},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2025.acl-long.482/}
}
```

The EAGLE-2 integration builds on EAGLE and EAGLE-2; please also cite:

```bibtex
@inproceedings{li2024eagle,
  author    = {Yuhui Li and Fangyun Wei and Chao Zhang and Hongyang Zhang},
  title     = {{EAGLE}: Speculative Sampling Requires Rethinking Feature Uncertainty},
  booktitle = {International Conference on Machine Learning},
  year      = {2024}
}
@inproceedings{li2024eagle2,
  author    = {Yuhui Li and Fangyun Wei and Chao Zhang and Hongyang Zhang},
  title     = {{EAGLE-2}: Faster Inference of Language Models with Dynamic Draft Trees},
  booktitle = {Empirical Methods in Natural Language Processing},
  year      = {2024}
}
```

## License

Apache License 2.0 (see `LICENSE`). `NOTICE` lists the files derived from other projects.

## Acknowledgements

`specdec/` grew out of specLLM, a speculative decoding testbed written by Brian Park, and its
speculative sampling loop and KV-cache wrapper are adapted from
[LLMSpeculativeSampling](https://github.com/feifeibear/LLMSpeculativeSampling). `eagle/` is
built on [EAGLE](https://github.com/SafeAILab/EAGLE) by Yuhui Li, Fangyun Wei, Chao Zhang and
Hongyang Zhang. The MT-Bench questions come from [FastChat](https://github.com/lm-sys/FastChat),
and the EAGLE target-model code is adapted from
[Hugging Face Transformers](https://github.com/huggingface/transformers).
