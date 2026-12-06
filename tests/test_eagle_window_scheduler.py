"""CPU test of the tree-depth selection in EaModel.window_scheduler (Method 1).

It runs EaModel.window_scheduler on CPU, without model weights:
the EAGLE helpers it calls (initialize_tree, tree_decoding, evaluate_posterior,
update_inference_inputs, ...) and the timer are replaced by stubs in the
eagle.model.ea_model namespace. The stubs return scripted acceptance lengths and
advance a fake clock, so the latency estimates seen by the scheduler are
deterministic. This only checks the selection logic; it says nothing about speed.

Run:  python tests/test_eagle_window_scheduler.py      (or: pytest tests/)
Needs torch, transformers, numpy (imports eagle.model.ea_model).
"""
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eagle.model.ea_model as em  # noqa: E402

INITIAL_TREE_DEPTH = 7  # cnets.Model.topK_genrate default depth, used by initialize_tree

# In EAGLE-2's topK_genrate, depth=d gives one initial top-k layer plus d expansion layers,
# so a verified path holds up to d + 1 draft tokens (plus the root token) and the accepted
# length lies in [0, d + 1]. The stubs below follow that.


class Sim:
    """Fake clock + scripted acceptance. a = per-layer draft cost, c = fixed draft cost,
    b = cost of the posterior-evaluation step (all in seconds)."""

    def __init__(self, accept_fn, a, c, b):
        self.accept_fn = accept_fn
        self.a, self.c, self.b = a, c, b
        self.clock = 0.0
        self.tree_depth = INITIAL_TREE_DEPTH
        self.gammas = []  # gamma passed to update_inference_inputs at each step

    # --- stubs -----------------------------------------------------------------
    def timer(self):
        return self.clock

    def _tree(self, depth):
        draft_tokens = torch.full((1, depth + 2), 5, dtype=torch.long)
        retrieve_indices = torch.arange(depth + 2).unsqueeze(0)
        return draft_tokens, retrieve_indices

    def initialize_past_key_values(self, base_model):
        return None, None, torch.zeros(1)

    def reset_tree_mode(self, model):
        return None

    def initialize_tree(self, input_ids, model, past_key_values, logits_processor):
        d, r = self._tree(self.tree_depth)
        return d, r, None, None, None, None, None

    def tree_decoding(self, model, draft_tokens, past_key_values, tree_position_ids, input_ids, retrieve_indices):
        return None, None, None

    def evaluate_posterior(self, logits, candidates, logits_processor):
        self.clock += self.b
        accept_length = int(self.accept_fn(self.tree_depth))
        assert 0 <= accept_length <= self.tree_depth + 1
        return torch.tensor(0), accept_length, None

    def update_inference_inputs(self, input_ids, candidates, best_candidate, accept_length, retrieve_indices,
                                logits_processor, new_token, past_key_values_data, current_length_data, model,
                                hidden_state_new, sample_p, gamma):
        self.clock += self.a * gamma + self.c
        self.gammas.append(gamma)
        self.tree_depth = gamma
        new = torch.full((1, accept_length + 1), 5, dtype=torch.long)
        input_ids = torch.cat([input_ids, new], dim=1)
        d, r = self._tree(gamma)
        return input_ids, d, r, None, None, new_token + accept_length + 1, None, None


def run(sim, max_gamma, h, acc_max, max_new_tokens=200):
    names = ["initialize_past_key_values", "reset_tree_mode", "initialize_tree", "tree_decoding",
             "evaluate_posterior", "update_inference_inputs", "timer"]
    saved = {n: getattr(em, n) for n in names}
    try:
        for n in names:
            setattr(em, n, getattr(sim, n))
        model = em.EaModel.__new__(em.EaModel)
        torch.nn.Module.__init__(model)
        model.ea_layer = types.SimpleNamespace(total_tokens=50, reset_kv=lambda: None)
        model.base_model = types.SimpleNamespace(model=types.SimpleNamespace(tree_mask=None))
        model.tokenizer = types.SimpleNamespace(eos_token_id=2, convert_tokens_to_ids=lambda t: 2)
        input_ids = torch.full((1, 20), 7, dtype=torch.long)
        out = model.window_scheduler(input_ids, temperature=0.0, log=True, max_new_tokens=max_new_tokens,
                                     max_gamma=max_gamma, context_window_length=h, truncated_accuracy=acc_max)
    finally:
        for n, f in saved.items():
            setattr(em, n, f)
    return out


def test_low_acceptance_picks_smallest_searched_depth():
    # Nothing is ever accepted -> estimated accuracy 0 -> objective = 1/(s*a + const), so the
    # smallest depth in the search range wins. In this code the search range is s = 4..max_gamma.
    sim = Sim(accept_fn=lambda depth: 0, a=0.002, c=0.003, b=0.0005)
    run(sim, max_gamma=8, h=5, acc_max=0.98, max_new_tokens=40)
    print("low acceptance   :", sim.gammas)
    assert sim.gammas[0] == 8          # first step uses max_gamma
    assert set(sim.gammas[1:]) == {4}


def test_full_acceptance_cheap_drafting_mostly_max_depth():
    # Every drafted token accepted and drafting is almost free relative to the fixed cost
    # -> objective increases with s -> max_gamma most of the time.
    # When the last h depths are all equal, the
    # least-squares fit of draft time vs. depth is degenerate (np.linalg.lstsq returns the
    # minimum-norm solution, which puts most of the time on the slope), so the scheduler
    # periodically drops to a smaller depth for one step.
    sim = Sim(accept_fn=lambda depth: depth + 1, a=1e-6, c=0.010, b=0.0005)
    run(sim, max_gamma=8, h=5, acc_max=0.98)
    print("full acceptance  :", sim.gammas)
    assert all(4 <= g <= 8 for g in sim.gammas)
    assert sim.gammas.count(8) > len(sim.gammas) / 2


def test_depth_stays_in_search_range():
    # Mixed acceptance; only checks the selected depth stays within [4, max_gamma].
    pattern = [3, 1, 4, 0, 2, 5, 1, 6, 2, 3]
    state = {"i": 0}

    def accept(depth):
        v = min(pattern[state["i"] % len(pattern)], depth + 1)
        state["i"] += 1
        return v

    sim = Sim(accept_fn=accept, a=0.002, c=0.003, b=0.0005)
    run(sim, max_gamma=9, h=7, acc_max=0.98)
    print("mixed acceptance :", sim.gammas)
    assert all(4 <= g <= 9 for g in sim.gammas)


if __name__ == "__main__":
    test_low_acceptance_picks_smallest_searched_depth()
    test_full_acceptance_cheap_drafting_mostly_max_depth()
    test_depth_stays_in_search_range()
    print("all stub tests passed")
