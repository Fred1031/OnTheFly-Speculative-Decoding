"""Run one decoding method on one prompt and report the result."""

import torch
from .sampling import (
    autoregressive_sampling,
    speculative_sampling,
    dynamic_speculative_sampling,
    dynamic_speculative_sampling_history,
    reinforcement_learning,
    window_scheduler,
)

SAMPLING_FN = {
    "autoregressive": autoregressive_sampling,
    "speculative": speculative_sampling,
    "upper_bound_speculative": speculative_sampling,
    "dynamic_speculative": dynamic_speculative_sampling,
    "dynamic_speculative_history": dynamic_speculative_sampling_history,
    "reinforcement_learning": reinforcement_learning,
    "window_scheduler": window_scheduler,
}


def inference(
    input_ids,
    tokenizer,
    n_tokens_to_generate,
    temperature,
    **kwargs,
):
    mode = kwargs.get("mode", "autoregressive")
    if mode not in SAMPLING_FN:
        raise ValueError(f"unknown mode: {mode}")
    sampling_fn = SAMPLING_FN[mode]

    output_ids, ret_args = sampling_fn(
        input_ids,
        tokenizer,
        n_tokens_to_generate,
        temperature,
        **kwargs,
    )
    time_elapsed = ret_args["total_time"]
    text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    if "history_ids" in ret_args:
        # history_ids tags every position of the output:
        # 0 prompt or untouched, 1 accepted draft token (green),
        # 2 resampled after a rejection (red), 3 appended by the target model (blue)
        history_ids = ret_args["history_ids"]

        new_text = ""
        for i, token_id in enumerate(output_ids[0]):
            tok = tokenizer.decode(token_id, skip_special_tokens=True)
            if history_ids[0, i] == 0:
                new_text += tok
            elif history_ids[0, i] == 1:
                new_text += f"\033[92m{tok}\033[0m"
            elif history_ids[0, i] == 2:
                new_text += f"\033[91m{tok}\033[0m"
            elif history_ids[0, i] == 3:
                new_text += f"\033[94m{tok}\033[0m"

            # grey box between tokens
            new_text += "\033[100m \033[0m"

        history_ids = history_ids[history_ids != 0]

        accepted = torch.sum(history_ids == 1).item()
        rejected = torch.sum(history_ids == 2).item()
        resampled = torch.sum(history_ids == 3).item()
        gen_tokens = accepted + rejected + resampled
        print(f"Accepted = {accepted}, Rejected = {rejected}, Resampled = {resampled}")
        print(f"Acceptance rate = {accepted / gen_tokens:.2f}")
        print(f"Rejection rate = {rejected / gen_tokens:.2f}")
        print(f"Resampling rate = {resampled / gen_tokens:.2f}")
        print("Other stats")
        print("acceptance_rate", ret_args["acceptance_rate"])
        print("draft_sample_count", ret_args["draft_sample_count"])
        print("target_sample_count", ret_args["target_sample_count"])
        print("thrown_away_count", ret_args["thrown_away_count"])
        print("accepted_count", ret_args["accepted_count"])
        print("resampled_count", ret_args["resampled_count"])

        print(new_text)

    torch.cuda.empty_cache()

    print("########################################")
    print(f"Text generated for {mode}")
    print("----------------------------------------")
    print(f"Text = {text}")
    print("----------------------------------------")
    print(f"Performance for {mode}")
    print("----------------------------------------")
    print(f"            Time = {time_elapsed:.2f}s")
    print(f"          Tokens = {output_ids.shape[1]}")
    print(f"       E2E Tok/s = {output_ids.shape[1] / time_elapsed:.2f}")
    print(f"   Prefill Tok/s = {ret_args['prefill_tok_per_sec']:.2f}")
    print(f"Generation Tok/s = {ret_args['generate_tok_per_sec']:.2f}")
    print("----------------------------------------")
    print("########################################")
