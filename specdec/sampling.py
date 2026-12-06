# Speculative sampling is adapted from LLMSpeculativeSampling
# (https://github.com/feifeibear/LLMSpeculativeSampling), Apache-2.0.
"""
Autoregressive sampling, speculative sampling, and the on-the-fly window-size
adaptation methods.

- KV cache is enabled for both models.
- The prefill and generation stages are timed separately: prefill processes the prompt
  in parallel and can be compute bound, while generation is memory bound because of the
  sequential dependency between new tokens.
- Every function returns (output_ids, statistics) and, when logfile_name is given,
  appends one CSV row of statistics per prompt.
"""

import csv
from collections import deque
from timeit import default_timer as timer

import torch
from .utils import sample, norm_logits, max_fn, calculate_average
from .kvcache import KVCacheModel
from .utils import device, torch_timer
from .predictor import QLearningAgent


def autoregressive_sampling(
    input_ids,
    tokenizer,
    N,
    temperature,
    model=None,
    top_k=0,
    top_p=0,
    logfile_name=None,
    **kwargs,
):
    """Autoregressive decoding with the target model only."""
    n = input_ids.shape[1]
    T = input_ids.shape[1] + N
    kv_cache = None

    ret_arg_handle = {}

    prefill_shape = input_ids.shape[1]
    prefill_start = 0
    prefill_end = 0
    gen_end = 0
    gen_start = 0

    while n < T:
        if kv_cache:
            # generation stage
            outputs = model(input_ids[:, -1:], use_cache=True, past_key_values=kv_cache)

        else:
            # prefill stage
            prefill_start = torch_timer()

            outputs = model(input_ids, use_cache=True)

            prefill_end = torch_timer()
            gen_start = prefill_end

        kv_cache = outputs.past_key_values
        logits = outputs.logits[::, -1, :]
        last_p = norm_logits(logits[-1:, :], temperature)

        next_token_id = sample(last_p)

        input_ids = torch.cat((input_ids, next_token_id), dim=-1)

        if next_token_id == tokenizer.eos_token_id:
            print("EOS found, exiting early")
            break

        n += 1

    gen_end = torch_timer()

    prefill_tokens = prefill_shape
    generate_tokens = input_ids.shape[1] - prefill_shape
    total_tokens = input_ids.shape[1]
    prefill_time = prefill_end - prefill_start
    generate_time = gen_end - gen_start
    total_time = gen_end - prefill_start
    prefill_tok_per_sec = prefill_shape / prefill_time
    generate_tok_per_sec = (input_ids.shape[1] - prefill_shape) / generate_time
    total_tok_per_sec = total_tokens / total_time

    if logfile_name:
        with open(logfile_name, "a") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    prefill_tokens,
                    generate_tokens,
                    total_tokens,
                    prefill_time,
                    generate_time,
                    total_time,
                    prefill_tok_per_sec,
                    generate_tok_per_sec,
                    total_tok_per_sec,
                ]
            )

    ret_arg_handle = {
        "prefill_tokens": prefill_shape,
        "generate_tokens": generate_tokens,
        "total_tokens": total_tokens,
        "prefill_time": prefill_time,
        "generate_time": generate_time,
        "total_time": total_time,
        "prefill_tok_per_sec": prefill_tok_per_sec,
        "generate_tok_per_sec": generate_tok_per_sec,
        "total_tok_per_sec": total_tok_per_sec,
    }

    return input_ids, ret_arg_handle


def speculative_sampling(
    input_ids,
    tokenizer,
    N,
    temperature,
    draft_model=None,
    target_model=None,
    gamma=4,
    random_seed=False,
    record_speculation=False,
    record_empirical_upper_bound=False,
    logfile_name=None,
    **kwargs,
):
    """Speculative decoding with a fixed window size gamma.
    With record_empirical_upper_bound=True every draft token is accepted (upper bound)."""
    n = input_ids.shape[1]
    T = input_ids.shape[1] + N
    draft_model_cache = KVCacheModel(draft_model, temperature)
    target_model_cache = KVCacheModel(target_model, temperature)

    ret_arg_handle = {}

    prefill_shape = input_ids.shape[1]

    if record_speculation:
        history_ids = torch.zeros((1, 2 * T), dtype=torch.long)
        draft_sample_count = 0
        target_sample_count = 0
        thrown_away_count = 0
        accepted_count = 0
        resampled_count = 0

    while input_ids.shape[1] < T:
        prefix_len = input_ids.shape[1]

        # Prefill the KVCache and record the time
        if draft_model_cache.prefill_cache_time == -1:
            prefill_start = torch_timer()

            x = draft_model_cache.generate(input_ids, gamma)
            _ = target_model_cache.generate(x, 1)

            prefill_end = target_model_cache.prefill_cache_time
            gen_start = prefill_end
        else:
            x = draft_model_cache.generate(input_ids, gamma)
            _ = target_model_cache.generate(x, 1)

        if record_speculation:
            draft_sample_count += gamma
            target_sample_count += gamma + 1

        n = prefix_len + gamma - 1

        # Determine whether to accept or reject the tokens
        for i in range(gamma):
            if random_seed:
                torch.manual_seed(random_seed)
            r = torch.rand(1, device=device)

            j = x[:, prefix_len + i]

            if (
                r
                > (target_model_cache._prob_history[:, prefix_len + i - 1, j])
                / (draft_model_cache._prob_history[:, prefix_len + i - 1, j])
                and not record_empirical_upper_bound
            ):
                # reject
                n = prefix_len + i - 1

                if record_speculation:
                    # draft tokens discarded in this window
                    thrown_away_count += gamma - i
                break

            if record_speculation:
                # accepted draft tokens (the extra target token is not counted)
                accepted_count += 1
                history_ids[0, prefix_len + i - 1] = 1

        # Append input_ids up to the accepted tokens
        input_ids = x[:, : n + 1]

        draft_model_cache.rollback(n + 1)

        if n < prefix_len + gamma - 1 and not record_empirical_upper_bound:
            # Reject someone, sample from the pos n
            q_minus_p = max_fn(
                target_model_cache._prob_history[:, n, :]
                - draft_model_cache._prob_history[:, n, :]
            )
            t = sample(q_minus_p)
            target_model_cache.rollback(n + 1)

            if record_speculation:
                # tag resampled tokens as 2 in history_ids
                history_ids[0, n] = 2

        else:
            # All draft tokens accepted: take the next token from the target model
            t = sample(target_model_cache._prob_history[:, -1, :])
            if record_speculation:
                target_sample_count += 1
                # target resampled as 3
                history_ids[0, n] = 3
            target_model_cache.rollback(n + 2)

        if record_speculation:
            # one token per step comes from the target model (resampled or appended)
            resampled_count += 1

        input_ids = torch.cat((input_ids, t), dim=1)

        # exit if eos was previously seen or if the current token is eos
        if torch.any(input_ids[:-gamma] == tokenizer.eos_token_id):
            print("EOS found, exiting early")
            break

    gen_end = torch_timer()

    prefill_tokens = prefill_shape
    generate_tokens = input_ids.shape[1] - prefill_shape
    total_tokens = input_ids.shape[1]
    prefill_time = prefill_end - prefill_start
    generate_time = gen_end - gen_start
    total_time = gen_end - prefill_start
    prefill_tok_per_sec = prefill_shape / prefill_time
    generate_tok_per_sec = (input_ids.shape[1] - prefill_shape) / generate_time
    total_tok_per_sec = total_tokens / total_time
    acceptance_rate = accepted_count / draft_sample_count

    if logfile_name:
        with open(logfile_name, "a") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    prefill_tokens,
                    generate_tokens,
                    total_tokens,
                    prefill_time,
                    generate_time,
                    total_time,
                    prefill_tok_per_sec,
                    generate_tok_per_sec,
                    total_tok_per_sec,
                    acceptance_rate,
                    draft_sample_count,
                    target_sample_count,
                    thrown_away_count,
                    accepted_count,
                    resampled_count,
                ]
            )

    ret_arg_handle = {
        "prefill_tokens": prefill_shape,
        "generate_tokens": generate_tokens,
        "total_tokens": total_tokens,
        "prefill_time": prefill_time,
        "generate_time": generate_time,
        "total_time": total_time,
        "prefill_tok_per_sec": prefill_tok_per_sec,
        "generate_tok_per_sec": generate_tok_per_sec,
        "total_tok_per_sec": total_tok_per_sec,
        "history_ids": history_ids,
        "history_logits_target": target_model_cache._logits_history,
        "history_logits_draft": draft_model_cache._logits_history,
        "acceptance_rate": acceptance_rate,
        "draft_sample_count": draft_sample_count,
        "target_sample_count": target_sample_count,
        "thrown_away_count": thrown_away_count,
        "accepted_count": accepted_count,
        "resampled_count": resampled_count,
    }

    return input_ids, ret_arg_handle


def dynamic_speculative_sampling(
    input_ids,
    tokenizer,
    N,
    temperature,
    draft_model=None,
    target_model=None,
    max_gamma=4,
    random_seed=False,
    record_speculation=False,
    logfile_name=None,
    **kwargs,
):
    """Method 2 (finite-state machine): decrease the window size by one after a
    rejection, increase it by one when all draft tokens are accepted."""
    n = input_ids.shape[1]
    T = input_ids.shape[1] + N
    prefill_shape = input_ids.shape[1]
    ret_arg_handle = {}

    draft_model_cache = KVCacheModel(draft_model, temperature)
    target_model_cache = KVCacheModel(target_model, temperature)

    if record_speculation:
        history_ids = torch.zeros((1, 2 * T), dtype=torch.long)
        draft_sample_count = 0
        target_sample_count = 0
        thrown_away_count = 0
        accepted_count = 0
        resampled_count = 0

    gamma = max_gamma
    while input_ids.shape[1] < T:
        prefix_len = input_ids.shape[1]

        if draft_model_cache.prefill_cache_time == -1:
            prefill_start = torch_timer()
            draft_model_cache.generate_cache_time = prefill_start
            target_model_cache.generate_cache_time = prefill_start

            x = draft_model_cache.generate(input_ids, gamma)
            _ = target_model_cache.generate(x, 1)

            prefill_end = target_model_cache.prefill_cache_time
            gen_start = prefill_end
        else:
            if gamma == 0:
                _ = target_model_cache.generate(input_ids, 1)
            else:
                x = draft_model_cache.generate(input_ids, gamma)
                _ = target_model_cache.generate(x, 1)

        if record_speculation:
            draft_sample_count += gamma
            target_sample_count += gamma + 1

        n = prefix_len + gamma - 1

        for i in range(gamma):
            if random_seed:
                torch.manual_seed(random_seed)
            r = torch.rand(1, device=device)
            j = x[:, prefix_len + i]

            if r > (target_model_cache._prob_history[:, prefix_len + i - 1, j]) / (
                draft_model_cache._prob_history[:, prefix_len + i - 1, j]
            ):
                # reject
                n = prefix_len + i - 1

                if record_speculation:
                    thrown_away_count += gamma - i
                break

            if record_speculation:
                accepted_count += 1
                history_ids[0, prefix_len + i - 1] = 1

        input_ids = x[:, : n + 1]

        draft_model_cache.rollback(n + 1)

        if n < prefix_len + gamma - 1:
            # reject someone, sample from the pos n
            q_minus_p = max_fn(
                target_model_cache._prob_history[:, n, :]
                - draft_model_cache._prob_history[:, n, :]
            )
            t = sample(q_minus_p)
            target_model_cache.rollback(n + 1)
            gamma = max(0, gamma - 1)

            if record_speculation:
                history_ids[0, n] = 2
        else:
            # all approx model decoding accepted
            t = sample(target_model_cache._prob_history[:, -1, :])

            # increase gamma
            gamma = min(gamma + 1, max_gamma)
            if record_speculation:
                target_sample_count += 1
                history_ids[0, n] = 3
            target_model_cache.rollback(n + 2)

        if record_speculation:
            resampled_count += 1

        input_ids = torch.cat((input_ids, t), dim=1)

        # exit if eos was previously seen or if the current token is eos
        if torch.any(input_ids[:-gamma] == tokenizer.eos_token_id):
            print("EOS found, exiting early")
            break

    gen_end = torch_timer()

    prefill_tokens = prefill_shape
    generate_tokens = input_ids.shape[1] - prefill_shape
    total_tokens = input_ids.shape[1]
    prefill_time = prefill_end - prefill_start
    generate_time = gen_end - gen_start
    total_time = gen_end - prefill_start
    prefill_tok_per_sec = prefill_shape / prefill_time
    generate_tok_per_sec = (input_ids.shape[1] - prefill_shape) / generate_time
    total_tok_per_sec = total_tokens / total_time
    acceptance_rate = accepted_count / draft_sample_count

    if logfile_name:
        with open(logfile_name, "a") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    prefill_tokens,
                    generate_tokens,
                    total_tokens,
                    prefill_time,
                    generate_time,
                    total_time,
                    prefill_tok_per_sec,
                    generate_tok_per_sec,
                    total_tok_per_sec,
                    acceptance_rate,
                    draft_sample_count,
                    target_sample_count,
                    thrown_away_count,
                    accepted_count,
                    resampled_count,
                ]
            )

    ret_arg_handle = {
        "prefill_tokens": prefill_shape,
        "generate_tokens": generate_tokens,
        "total_tokens": total_tokens,
        "prefill_time": prefill_time,
        "generate_time": generate_time,
        "total_time": total_time,
        "prefill_tok_per_sec": prefill_tok_per_sec,
        "generate_tok_per_sec": generate_tok_per_sec,
        "total_tok_per_sec": total_tok_per_sec,
        "history_ids": history_ids,
        "history_logits_target": target_model_cache._logits_history,
        "history_logits_draft": draft_model_cache._logits_history,
        "acceptance_rate": acceptance_rate,
        "draft_sample_count": draft_sample_count,
        "target_sample_count": target_sample_count,
        "thrown_away_count": thrown_away_count,
        "accepted_count": accepted_count,
        "resampled_count": resampled_count,
    }

    return input_ids, ret_arg_handle


def dynamic_speculative_sampling_history(
    input_ids,
    tokenizer,
    N,
    temperature,
    draft_model=None,
    target_model=None,
    max_gamma=4,
    random_seed=False,
    record_speculation=True,
    logfile_name=None,
    **kwargs,
):
    """Method 3 (finite-state machine with a token cache): the cache starts with the
    prompt tokens and collects accepted tokens. The window grows by two when a drafted
    token is cached and a draft token was rejected, by one on a cache hit alone, and
    shrinks by one otherwise."""
    token_cache = {}
    n = input_ids.shape[1]
    T = input_ids.shape[1] + N
    prefill_shape = input_ids.shape[1]
    ret_arg_handle = {}

    # fill the token cache with counts of each token
    for i in range(input_ids.shape[1]):
        token = input_ids[0, i].item()
        token_cache[token] = token_cache.get(token, 0) + 1

    # sort by frequency
    token_cache = dict(
        sorted(token_cache.items(), key=lambda item: item[1], reverse=True)
    )

    draft_model_cache = KVCacheModel(draft_model, temperature)
    target_model_cache = KVCacheModel(target_model, temperature)

    if record_speculation:
        history_ids = torch.zeros((1, 2 * T), dtype=torch.long)
        draft_sample_count = 0
        target_sample_count = 0
        thrown_away_count = 0
        accepted_count = 0
        resampled_count = 0

    gamma = max_gamma
    while input_ids.shape[1] < T:
        prefix_len = input_ids.shape[1]

        if draft_model_cache.prefill_cache_time == -1:
            prefill_start = torch_timer()
            draft_model_cache.generate_cache_time = prefill_start
            target_model_cache.generate_cache_time = prefill_start

            x = draft_model_cache.generate(input_ids, gamma)
            _ = target_model_cache.generate(x, 1)

            prefill_end = target_model_cache.prefill_cache_time
            gen_start = prefill_end
        else:
            if gamma == 0:
                _ = target_model_cache.generate(input_ids, 1)
            else:
                x = draft_model_cache.generate(input_ids, gamma)
                _ = target_model_cache.generate(x, 1)

        if record_speculation:
            draft_sample_count += gamma
            target_sample_count += gamma + 1

        n = prefix_len + gamma - 1

        cache_hit = False

        for i in range(gamma):
            if random_seed:
                torch.manual_seed(random_seed)
            r = torch.rand(1, device=device)
            j = x[:, prefix_len + i]

            cache_hit = cache_hit or j.item() in token_cache

            if r > (target_model_cache._prob_history[:, prefix_len + i - 1, j]) / (
                draft_model_cache._prob_history[:, prefix_len + i - 1, j]
            ):
                # reject
                n = prefix_len + i - 1

                if record_speculation:
                    thrown_away_count += gamma - i
                break

            if record_speculation:
                accepted_count += 1
                history_ids[0, prefix_len + i - 1] = 1

        input_ids = x[:, : n + 1]

        draft_model_cache.rollback(n + 1)

        # add tokens to token_cache
        for i in range(prefix_len, n + 1):
            token = input_ids[0, i].item()
            token_cache[token] = token_cache.get(token, 0) + 1

        if n < prefix_len + gamma - 1:
            # reject someone, sample from the pos n
            q_minus_p = max_fn(
                target_model_cache._prob_history[:, n, :]
                - draft_model_cache._prob_history[:, n, :]
            )
            t = sample(q_minus_p)
            target_model_cache.rollback(n + 1)

            if record_speculation:
                history_ids[0, n] = 2

        else:
            # all approx model decoding accepted
            t = sample(target_model_cache._prob_history[:, -1, :])
            if record_speculation:
                target_sample_count += 1
                # target resampled as 3
                history_ids[0, n] = 3
            target_model_cache.rollback(n + 2)

        if record_speculation:
            resampled_count += 1

        input_ids = torch.cat((input_ids, t), dim=1)

        # exit if eos was previously seen or if the current token is eos
        if torch.any(input_ids[:-gamma] == tokenizer.eos_token_id):
            print("EOS found, exiting early")
            break

        accepted = n < prefix_len + gamma - 1
        if cache_hit and accepted:
            gamma = min(gamma + 2, max_gamma)
        elif cache_hit:
            gamma = min(gamma + 1, max_gamma)
        else:
            gamma = max(1, gamma - 1)

    gen_end = torch_timer()

    prefill_tokens = prefill_shape
    generate_tokens = input_ids.shape[1] - prefill_shape
    total_tokens = input_ids.shape[1]
    prefill_time = prefill_end - prefill_start
    generate_time = gen_end - gen_start
    total_time = gen_end - prefill_start
    prefill_tok_per_sec = prefill_shape / prefill_time
    generate_tok_per_sec = (input_ids.shape[1] - prefill_shape) / generate_time
    total_tok_per_sec = total_tokens / total_time
    acceptance_rate = accepted_count / draft_sample_count

    if logfile_name:
        with open(logfile_name, "a") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    prefill_tokens,
                    generate_tokens,
                    total_tokens,
                    prefill_time,
                    generate_time,
                    total_time,
                    prefill_tok_per_sec,
                    generate_tok_per_sec,
                    total_tok_per_sec,
                    acceptance_rate,
                    draft_sample_count,
                    target_sample_count,
                    thrown_away_count,
                    accepted_count,
                    resampled_count,
                ]
            )

    ret_arg_handle = {
        "prefill_tokens": prefill_shape,
        "generate_tokens": generate_tokens,
        "total_tokens": total_tokens,
        "prefill_time": prefill_time,
        "generate_time": generate_time,
        "total_time": total_time,
        "prefill_tok_per_sec": prefill_tok_per_sec,
        "generate_tok_per_sec": generate_tok_per_sec,
        "total_tok_per_sec": total_tok_per_sec,
        "history_ids": history_ids,
        "history_logits_target": target_model_cache._logits_history,
        "history_logits_draft": draft_model_cache._logits_history,
        "acceptance_rate": acceptance_rate,
        "draft_sample_count": draft_sample_count,
        "target_sample_count": target_sample_count,
        "thrown_away_count": thrown_away_count,
        "accepted_count": accepted_count,
        "resampled_count": resampled_count,
    }

    return input_ids, ret_arg_handle


def reinforcement_learning(
    input_ids,
    tokenizer,
    N,
    temperature,
    draft_model=None,
    target_model=None,
    max_gamma=4,
    random_seed=False,
    record_speculation=True,
    logfile_name=None,
    **kwargs,
):
    """Method 4 (Q-learning): the agent's state is the window size, its actions change
    the window size by -1, 0 or +1 (within [1, max_gamma]), and the reward is +1 when all
    draft tokens are accepted and -1 otherwise. An agent passed as kwargs["agent"] keeps
    learning across prompts."""
    n = input_ids.shape[1]
    T = input_ids.shape[1] + N
    prefill_shape = input_ids.shape[1]
    ret_arg_handle = {}

    # actions correspond to change in gamma: decrease, no change, increase
    actions = [i for i in range(-1, 2)]
    agent = kwargs.get("agent", QLearningAgent(actions))

    draft_model_cache = KVCacheModel(draft_model, temperature)
    target_model_cache = KVCacheModel(target_model, temperature)

    if record_speculation:
        history_ids = torch.zeros((1, 2 * T), dtype=torch.long)
        draft_sample_count = 0
        target_sample_count = 0
        thrown_away_count = 0
        accepted_count = 0
        resampled_count = 0

    gamma = max_gamma
    while input_ids.shape[1] < T:
        accepted = True
        prefix_len = input_ids.shape[1]

        if draft_model_cache.prefill_cache_time == -1:
            prefill_start = torch_timer()
            draft_model_cache.generate_cache_time = prefill_start
            target_model_cache.generate_cache_time = prefill_start

            x = draft_model_cache.generate(input_ids, gamma)
            _ = target_model_cache.generate(x, 1)

            prefill_end = target_model_cache.prefill_cache_time
            gen_start = prefill_end
        else:
            if gamma == 0:
                _ = target_model_cache.generate(input_ids, 1)
            else:
                x = draft_model_cache.generate(input_ids, gamma)
                _ = target_model_cache.generate(x, 1)

        if record_speculation:
            draft_sample_count += gamma
            target_sample_count += gamma + 1

        n = prefix_len + gamma - 1

        for i in range(gamma):
            if random_seed:
                torch.manual_seed(random_seed)
            r = torch.rand(1, device=device)
            j = x[:, prefix_len + i]

            if r > (target_model_cache._prob_history[:, prefix_len + i - 1, j]) / (
                draft_model_cache._prob_history[:, prefix_len + i - 1, j]
            ):
                # reject
                n = prefix_len + i - 1

                accepted = False
                if record_speculation:
                    thrown_away_count += gamma - i
                break

            if record_speculation:
                accepted_count += 1
                history_ids[0, prefix_len + i - 1] = 1

        input_ids = x[:, : n + 1]

        draft_model_cache.rollback(n + 1)

        if n < prefix_len + gamma - 1:
            # reject someone, sample from the pos n
            q_minus_p = max_fn(
                target_model_cache._prob_history[:, n, :]
                - draft_model_cache._prob_history[:, n, :]
            )
            t = sample(q_minus_p)
            target_model_cache.rollback(n + 1)

            if record_speculation:
                history_ids[0, n] = 2
        else:
            # all approx model decoding accepted
            t = sample(target_model_cache._prob_history[:, -1, :])

            if record_speculation:
                target_sample_count += 1
                history_ids[0, n] = 3
            target_model_cache.rollback(n + 2)

        if record_speculation:
            resampled_count += 1

        input_ids = torch.cat((input_ids, t), dim=1)

        # state: current window size
        state = gamma
        # action: change of the window size
        action = agent.get_action(state)
        # apply the action and keep gamma within [1, max_gamma]
        gamma = max(1, min(gamma + action, max_gamma))
        next_state = gamma
        reward = 1 if accepted else -1
        agent.learn(state, action, reward, next_state)

        # exit if eos was previously seen or if the current token is eos
        if torch.any(input_ids[:-gamma] == tokenizer.eos_token_id):
            print("EOS found, exiting early")
            break

    gen_end = torch_timer()

    prefill_tokens = prefill_shape
    generate_tokens = input_ids.shape[1] - prefill_shape
    total_tokens = input_ids.shape[1]
    prefill_time = prefill_end - prefill_start
    generate_time = gen_end - gen_start
    total_time = gen_end - prefill_start
    prefill_tok_per_sec = prefill_shape / prefill_time
    generate_tok_per_sec = (input_ids.shape[1] - prefill_shape) / generate_time
    total_tok_per_sec = total_tokens / total_time
    acceptance_rate = accepted_count / draft_sample_count

    if logfile_name:
        with open(logfile_name, "a") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    prefill_tokens,
                    generate_tokens,
                    total_tokens,
                    prefill_time,
                    generate_time,
                    total_time,
                    prefill_tok_per_sec,
                    generate_tok_per_sec,
                    total_tok_per_sec,
                    acceptance_rate,
                    draft_sample_count,
                    target_sample_count,
                    thrown_away_count,
                    accepted_count,
                    resampled_count,
                ]
            )

    ret_arg_handle = {
        "prefill_tokens": prefill_shape,
        "generate_tokens": generate_tokens,
        "total_tokens": total_tokens,
        "prefill_time": prefill_time,
        "generate_time": generate_time,
        "total_time": total_time,
        "prefill_tok_per_sec": prefill_tok_per_sec,
        "generate_tok_per_sec": generate_tok_per_sec,
        "total_tok_per_sec": total_tok_per_sec,
        "history_ids": history_ids,
        "history_logits_target": target_model_cache._logits_history,
        "history_logits_draft": draft_model_cache._logits_history,
        "acceptance_rate": acceptance_rate,
        "draft_sample_count": draft_sample_count,
        "target_sample_count": target_sample_count,
        "thrown_away_count": thrown_away_count,
        "accepted_count": accepted_count,
        "resampled_count": resampled_count,
    }

    return input_ids, ret_arg_handle


def window_scheduler(
    input_ids,
    tokenizer,
    N,
    temperature,
    draft_model=None,
    target_model=None,
    max_gamma=4,
    random_seed=False,
    record_speculation=True,
    logfile_name=None,
    **kwargs,
):
    """Method 1 (analytical model). After each verification step, choose the window size
    s in [1, max_gamma] that maximizes (1 - r^s) / (1 - r) / (s * a_hat + b_hat), where
    a_hat is the mean drafting time per token, b_hat the mean verification time and r the
    single-token acceptance estimate, all over the last context_window_length steps;
    r is capped at truncated_accuracy. Once the sequence is longer than 200 tokens and
    drafting a token takes longer than a verification step, drafting stops (gamma = 0).

    kwargs: context_window_length (default 7), truncated_accuracy (default 0.8).
    The mean window size is written as an extra CSV column (average_gamma)."""
    n = input_ids.shape[1]
    T = input_ids.shape[1] + N
    prefill_shape = input_ids.shape[1]
    ret_arg_handle = {}

    draft_model_cache = KVCacheModel(draft_model, temperature)
    target_model_cache = KVCacheModel(target_model, temperature)

    if record_speculation:
        history_ids = torch.zeros((1, 2 * T), dtype=torch.long)
        draft_sample_count = 0
        target_sample_count = 0
        thrown_away_count = 0
        accepted_count = 0
        resampled_count = 0

    gamma = max_gamma

    # a: drafting time per token, b: verification time,
    # r: single-token acceptance estimate; all over the last max_length steps
    context_window_length = kwargs.get("context_window_length", 7)
    truncated_accuracy = kwargs.get("truncated_accuracy", 0.8)
    max_length = context_window_length
    gamma_list = deque(maxlen=max_length)  # accepted draft tokens per step
    gammas = []  # window size of every step
    accepted_list = deque(maxlen=max_length)  # 1 if the step ended with a rejection
    a = deque(maxlen=max_length)
    b = deque(maxlen=max_length)

    while input_ids.shape[1] < T:

        gammas.append(gamma)

        prefix_len = input_ids.shape[1]

        if draft_model_cache.prefill_cache_time == -1:
            prefill_start = torch_timer()
            draft_model_cache.generate_cache_time = prefill_start
            target_model_cache.generate_cache_time = prefill_start

            start = timer()
            x = draft_model_cache.generate(input_ids, gamma)
            end = timer()
            a.append((end - start) / gamma)

            start = timer()
            _ = target_model_cache.generate(x, 1)
            end = timer()
            b.append(end - start)

            prefill_end = target_model_cache.prefill_cache_time
            gen_start = prefill_end
        else:
            if gamma == 0:
                x = input_ids
                _ = target_model_cache.generate(x, 1)
            else:
                # a estimator
                start = timer()
                x = draft_model_cache.generate(input_ids, gamma)
                end = timer()
                a.append((end - start) / gamma)

                # b estimator
                start = timer()
                _ = target_model_cache.generate(x, 1)
                end = timer()
                b.append(end - start)

        if record_speculation:
            draft_sample_count += gamma
            target_sample_count += gamma + 1

        n = prefix_len + gamma - 1

        for i in range(gamma):
            if random_seed:
                torch.manual_seed(random_seed)
            r = torch.rand(1, device=device)
            j = x[:, prefix_len + i]

            if r > (target_model_cache._prob_history[:, prefix_len + i - 1, j]) / (
                draft_model_cache._prob_history[:, prefix_len + i - 1, j]
            ):
                # reject
                n = prefix_len + i - 1

                if record_speculation:
                    thrown_away_count += gamma - i
                break

            if record_speculation:
                accepted_count += 1
                history_ids[0, prefix_len + i - 1] = 1

        input_ids = x[:, : n + 1]

        draft_model_cache.rollback(n + 1)

        if n < prefix_len + gamma - 1:

            accepted_list.append(1)
            gamma_list.append(n - prefix_len + 1)

            # reject someone, sample from the pos n
            q_minus_p = max_fn(
                target_model_cache._prob_history[:, n, :]
                - draft_model_cache._prob_history[:, n, :]
            )
            t = sample(q_minus_p)
            target_model_cache.rollback(n + 1)

            if record_speculation:
                history_ids[0, n] = 2
        else:

            if gamma != 0:
                gamma_list.append(gamma)
                accepted_list.append(0)

            # all approx model decoding accepted
            t = sample(target_model_cache._prob_history[:, -1, :])

            if record_speculation:
                target_sample_count += 1
                history_ids[0, n] = 3
            target_model_cache.rollback(n + 2)

        if record_speculation:
            resampled_count += 1

        input_ids = torch.cat((input_ids, t), dim=1)

        a_hat = calculate_average(a)
        b_hat = calculate_average(b)

        if n > 200 and a_hat > b_hat:
            gamma = 0
        else:
            # gamma = argmax_s (1 - r^s) / (1 - r) / (s * a_hat + b_hat)
            gamma = 1
            max_value = 0
            r = sum(gamma_list) / (sum(gamma_list) + sum(accepted_list))
            r = min(r, truncated_accuracy)

            for i in range(max_gamma):
                s = i + 1
                objective = (1 - pow(r, s)) / (1 - r) / (s * a_hat + b_hat)
                if objective > max_value:
                    max_value = objective
                    gamma = s

        # exit if eos was previously seen or if the current token is eos
        if torch.any(input_ids[:-gamma] == tokenizer.eos_token_id):
            print("EOS found, exiting early")
            break

    gen_end = torch_timer()

    prefill_tokens = prefill_shape
    generate_tokens = input_ids.shape[1] - prefill_shape
    total_tokens = input_ids.shape[1]
    prefill_time = prefill_end - prefill_start
    generate_time = gen_end - gen_start
    total_time = gen_end - prefill_start
    prefill_tok_per_sec = prefill_shape / prefill_time
    generate_tok_per_sec = (input_ids.shape[1] - prefill_shape) / generate_time
    total_tok_per_sec = total_tokens / total_time
    acceptance_rate = accepted_count / draft_sample_count
    average_gamma = sum(gammas) / len(gammas)

    if logfile_name:
        with open(logfile_name, "a") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    prefill_tokens,
                    generate_tokens,
                    total_tokens,
                    prefill_time,
                    generate_time,
                    total_time,
                    prefill_tok_per_sec,
                    generate_tok_per_sec,
                    total_tok_per_sec,
                    acceptance_rate,
                    draft_sample_count,
                    target_sample_count,
                    thrown_away_count,
                    accepted_count,
                    resampled_count,
                    average_gamma,
                ]
            )

    ret_arg_handle = {
        "prefill_tokens": prefill_shape,
        "generate_tokens": generate_tokens,
        "total_tokens": total_tokens,
        "prefill_time": prefill_time,
        "generate_time": generate_time,
        "total_time": total_time,
        "prefill_tok_per_sec": prefill_tok_per_sec,
        "generate_tok_per_sec": generate_tok_per_sec,
        "total_tok_per_sec": total_tok_per_sec,
        "history_ids": history_ids,
        "history_logits_target": target_model_cache._logits_history,
        "history_logits_draft": draft_model_cache._logits_history,
        "acceptance_rate": acceptance_rate,
        "draft_sample_count": draft_sample_count,
        "target_sample_count": target_sample_count,
        "thrown_away_count": thrown_away_count,
        "accepted_count": accepted_count,
        "resampled_count": resampled_count,
        "average_gamma": average_gamma,
    }

    return input_ids, ret_arg_handle
