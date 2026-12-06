"""Benchmark one decoding method on one dataset and write per-prompt statistics to CSV."""

import csv
import os
from tqdm import tqdm
from datasets import load_dataset

from .inference import inference
from .utils import device, load_models, get_gpu_name, warmup
from .predictor import QLearningAgent

MODE_NAME = {
    "ars": "autoregressive",
    "sps": "speculative",
    "usps": "upper_bound_speculative",
    "dsps": "dynamic_speculative",
    "dhsps": "dynamic_speculative_history",
    "rl": "reinforcement_learning",
    "schedule": "window_scheduler",
}

# Prompt format per model organization (first part of the Hugging Face model ID).
PROMPT_STRUCTURES = {
    "meta-llama": "<s>[INST] <<SYS>>{system_prompt}\n<</SYS>>\n\n{document} [/INST]",
    "codellama": "<s>[INST] <<SYS>>{system_prompt}\n<</SYS>>\n\n{document} [/INST]",
    "openlm-research": "<s>[INST] <<SYS>>{system_prompt}\n<</SYS>>\n\n{document} [/INST]",
    "bigscience": "{system_prompt}\n\nUser: {document}\nAssistant:",
    "facebook": "{system_prompt}\n\nUser: {document}\nAssistant:",
    "google": "<bos><start_of_turn>user\n{system_prompt}.\n\n{document}<end_of_turn>\n<start_of_turn>model",
    "stabilityai": "{system_prompt}<|USER|>{document}<|ASSISTANT|>",
    "openai-community": "{system_prompt}\n\nUser: {document}\nAssistant:",
    "databricks": "{system_prompt}\n\nUser: {document}\nAssistant:",
    "lmsys": "<s>[INST] <<SYS>>{system_prompt}\n<</SYS>>\n\n{document} [/INST]",
}
DEFAULT_PROMPT_STRUCTURE = "{system_prompt}\n\nUser: {document}\nAssistant:"

# dataset name -> (Hugging Face dataset, config, split, field, tokens to generate, system prompt)
DATASETS = {
    "xsum": (
        "EdinburghNLP/xsum", None, "test", "document", 50,
        "You write 2 sentence summaries of new articles. Do not write any more. Keep it brief and to the point, no yapping",
    ),
    "openai_humaneval": (
        "openai_humaneval", None, "test", "prompt", 150,
        "You are an expert programmer that helps to complete Python code. Given the code from the user, please complete the rest of the code to the best of your ability",
    ),
    "finance-alpaca": (
        "gbharti/finance-alpaca", None, "train", "instruction", 500,
        "You are a finance expert. Answer the following questions to the best of your knowledge, and yap as much as possible",
    ),
    "gsm8k": (
        "gsm8k", "main", "test", "question", 250,
        "You are given a math question, and your task is to answer it. Then provide a step-by-step walkthrough on how you got the answer to the question",
    ),
}

CSV_HEADER = [
    "prefill_tokens",
    "generate_tokens",
    "total_tokens",
    "prefill_time",
    "generate_time",
    "total_time",
    "prefill_tok_per_sec",
    "generate_tok_per_sec",
    "total_tok_per_sec",
    "acceptance_rate",
    "draft_sample_count",
    "target_sample_count",
    "thrown_away_count",
    "accepted_count",
    "resampled_count",
]


def benchmark(
    draft_model_path,
    target_model_path,
    dataset_name,
    gamma=4,
    max_gamma=None,
    temperature=0.0,
    n_tokens_to_generate=None,
    mode="ars",
    samples=25,
    context_window_length=7,
    truncated_accuracy=0.8,
    use_fa=False,
    use_4bit=False,
    use_8bit=False,
):
    """Run `mode` on the first `samples` prompts of `dataset_name`.

    gamma is the window size of sps/usps; max_gamma (default: gamma) is the largest
    window size of the adaptive modes. n_tokens_to_generate defaults to the
    per-dataset length in DATASETS. Statistics go to logs/<run>.csv."""
    if max_gamma is None:
        max_gamma = gamma
    os.makedirs("logs", exist_ok=True)

    gpu_name = get_gpu_name()
    temperature_str = str(temperature).replace(".", "_")

    tokenizer, draft_model, target_model = load_models(
        draft_model_path,
        target_model_path,
        load_one=mode == "ars",
        use_fa=use_fa,
        use_4bit=use_4bit,
        use_8bit=use_8bit,
    )

    draft_model_name = draft_model_path.split("/")[-1]
    target_model_name = target_model_path.split("/")[-1]
    dataset_name = dataset_name.split("/")[-1]
    if mode == "ars":
        logfile_name = f"logs/{mode}_{dataset_name}_{target_model_name}_{gpu_name}_t{temperature_str}.csv"
    elif mode in ("sps", "usps"):
        logfile_name = f"logs/{mode}_{dataset_name}_d{draft_model_name}_t{target_model_name}_{gpu_name}_t{temperature_str}_g{gamma}.csv"
    elif mode == "schedule":
        logfile_name = f"logs/{mode}_{dataset_name}_d{draft_model_name}_t{target_model_name}_{gpu_name}_t{temperature_str}_g{max_gamma}_w{context_window_length}_a{truncated_accuracy}.csv"
    else:
        logfile_name = f"logs/{mode}_{dataset_name}_d{draft_model_name}_t{target_model_name}_{gpu_name}_t{temperature_str}_g{max_gamma}.csv"

    with open(logfile_name, "w", newline="") as file:
        writer = csv.writer(file)
        header = CSV_HEADER + (["average_gamma"] if mode == "schedule" else [])
        writer.writerow(header)

    model_group = target_model_path.split("/")[0]
    prompt_structure = PROMPT_STRUCTURES.get(model_group, DEFAULT_PROMPT_STRUCTURE)

    # Load the dataset and build the prompts
    hf_name, hf_config, split, field, dataset_tokens, system_prompt = DATASETS[dataset_name]
    if n_tokens_to_generate is None:
        n_tokens_to_generate = dataset_tokens
    dataset = load_dataset(hf_name, hf_config) if hf_config else load_dataset(hf_name)
    documents = dataset[split][field][:samples]
    prompts = [
        prompt_structure.format(system_prompt=system_prompt, document=document)
        for document in documents
    ]

    # one Q-learning agent per run, so that --mode rl keeps learning across prompts
    actions = [i for i in range(-1, 2)]
    agent = QLearningAgent(actions)

    for prompt in tqdm(prompts):
        input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

        warmup()
        inference(
            input_ids,
            tokenizer,
            n_tokens_to_generate,
            temperature,
            model=target_model,
            draft_model=draft_model,
            target_model=target_model,
            gamma=gamma,
            max_gamma=max_gamma,
            logfile_name=logfile_name,
            record_speculation=True,
            record_empirical_upper_bound=mode == "usps",
            mode=MODE_NAME[mode],
            agent=agent,
            context_window_length=context_window_length,
            truncated_accuracy=truncated_accuracy,
        )

    del tokenizer, draft_model, target_model

    # report the averages over the prompts of this run
    with open(logfile_name, "r") as file:
        reader = csv.DictReader(file)
        total_prefill_time = 0
        total_generate_time = 0
        total_prefill_tokens = 0
        total_generate_tokens = 0
        total_prefill_tok_per_sec = 0
        total_generate_tok_per_sec = 0
        total_acceptance_rate = 0
        total_draft_sample_count = 0
        total_target_sample_count = 0
        total_thrown_away_count = 0
        total_accepted_count = 0
        total_resampled_count = 0
        total_total_tokens = 0
        total_total_time = 0
        total_total_tok_per_sec = 0

        for row in reader:
            total_prefill_time += float(row["prefill_time"])
            total_generate_time += float(row["generate_time"])
            total_prefill_tokens += int(row["prefill_tokens"])
            total_generate_tokens += int(row["generate_tokens"])
            total_prefill_tok_per_sec += float(row["prefill_tok_per_sec"])
            total_generate_tok_per_sec += float(row["generate_tok_per_sec"])
            if mode != "ars":
                total_acceptance_rate += float(row["acceptance_rate"])
                total_draft_sample_count += int(row["draft_sample_count"])
                total_target_sample_count += int(row["target_sample_count"])
                total_thrown_away_count += int(row["thrown_away_count"])
                total_accepted_count += int(row["accepted_count"])
                total_resampled_count += int(row["resampled_count"])
            total_total_tokens += int(row["total_tokens"])
            total_total_time += float(row["total_time"])
            total_total_tok_per_sec += float(row["total_tok_per_sec"])

        total_prefill_time /= samples
        total_generate_time /= samples
        total_prefill_tokens /= samples
        total_generate_tokens /= samples
        total_prefill_tok_per_sec /= samples
        total_generate_tok_per_sec /= samples
        total_acceptance_rate /= samples
        total_draft_sample_count /= samples
        total_target_sample_count /= samples
        total_thrown_away_count /= samples
        total_accepted_count /= samples
        total_resampled_count /= samples
        total_total_tokens /= samples
        total_total_time /= samples
        total_total_tok_per_sec /= samples

        print(f"Average prefill time: {total_prefill_time}")
        print(f"Average generate time: {total_generate_time}")
        print(f"Average prefill tokens: {total_prefill_tokens}")
        print(f"Average generate tokens: {total_generate_tokens}")
        print(f"Average prefill tok per sec: {total_prefill_tok_per_sec}")
        print(f"Average generate tok per sec: {total_generate_tok_per_sec}")
        print(f"Average acceptance rate: {total_acceptance_rate}")
        print(f"Average draft sample count: {total_draft_sample_count}")
        print(f"Average target sample count: {total_target_sample_count}")
        print(f"Average thrown away count: {total_thrown_away_count}")
        print(f"Average accepted count: {total_accepted_count}")
        print(f"Average resampled count: {total_resampled_count}")
        print(f"Average total tokens: {total_total_tokens}")
        print(f"Average total time: {total_total_time}")
        print(f"Average total tok per sec: {total_total_tok_per_sec}")
        print(f"Log file: {logfile_name}")
