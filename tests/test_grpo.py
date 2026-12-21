import copy
import itertools
import json
import math
import sys
import types
from collections import Counter

import numpy as np
import pytest
import torch
from transformers import BatchEncoding, GPT2Config, GPT2LMHeadModel

import rlvr_speedrun.grpo as grpo
from rlvr_speedrun.countdown import Puzzle
from rlvr_speedrun.countdown import split_prompt as _split_prompt
from rlvr_speedrun.grpo import GRPOConfig, grpo_step, run


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __len__(self):
        return 40

    def encode(self, text, add_special_tokens=True):
        return [2 + (ord(char) % 30) for char in text[:12]]

    def __call__(self, prompts, return_tensors="pt", padding=True, pad_to_multiple_of=None):
        rows = [self.encode(prompt) for prompt in prompts]
        width = max(map(len, rows))
        input_ids = [[self.pad_token_id] * (width - len(row)) + row for row in rows]
        mask = [[int(token != self.pad_token_id) for token in row] for row in input_ids]
        return BatchEncoding(
            {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }
        )

    def batch_decode(self, sequences, skip_special_tokens=True):
        return [
            "<answer>1 + 2</answer>" if index % 2 == 0 else "<answer>1 + 1</answer>"
            for index, _ in enumerate(sequences)
        ]

    def decode(self, sequence, skip_special_tokens=False):
        return "</answer>"


def test_single_grpo_step_has_finite_loss_and_updates_parameters():
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=40,
        n_positions=64,
        n_ctx=64,
        n_embd=16,
        n_layer=1,
        n_head=2,
        pad_token_id=0,
        eos_token_id=1,
    )
    model = GPT2LMHeadModel(config)
    reference = copy.deepcopy(model)
    tokenizer = TinyTokenizer()
    run_config = GRPOConfig(group_size=2, prompts_per_step=1, max_new_tokens=4, temperature=1.0, kl_coef=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    result = grpo_step(
        model,
        reference,
        tokenizer,
        [Puzzle((1, 2), 3)],
        run_config,
        optimizer,
        torch.device("cpu"),
    )
    assert torch.isfinite(torch.tensor(result["loss"]))
    assert result["grad_norm"] >= 0  # logged with the default grad_clip
    assert any(not torch.equal(old, new) for old, new in zip(before, model.parameters()))


def test_grpo_step_without_reference_model_has_zero_kl():
    torch.manual_seed(1)
    config = GPT2Config(
        vocab_size=40,
        n_positions=64,
        n_ctx=64,
        n_embd=16,
        n_layer=1,
        n_head=2,
        pad_token_id=0,
        eos_token_id=1,
    )
    model = GPT2LMHeadModel(config)
    tokenizer = TinyTokenizer()
    run_config = GRPOConfig(group_size=2, prompts_per_step=1, max_new_tokens=4, temperature=1.0, kl_coef=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    result = grpo_step(
        model,
        None,
        tokenizer,
        [Puzzle((1, 2), 3)],
        run_config,
        optimizer,
        torch.device("cpu"),
    )
    assert result["kl"] == 0.0


def _patch_tiny_training(monkeypatch, tmp_path, calls=None):
    config = GPT2Config(
        vocab_size=40,
        n_positions=64,
        n_ctx=64,
        n_embd=16,
        n_layer=1,
        n_head=2,
        pad_token_id=0,
        eos_token_id=1,
    )
    model = GPT2LMHeadModel(config)
    tokenizer = TinyTokenizer()
    if calls is None:
        calls = []

    def load_model(_name, _device, _dtype):
        calls.append(True)
        return model, torch.device("cpu")

    monkeypatch.setattr(grpo, "load_tokenizer", lambda _name: tokenizer)
    monkeypatch.setattr(grpo, "load_causal_model", load_model)
    return model, tokenizer, calls


def test_run_defers_periodic_eval_until_eval_start_step(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    config = GRPOConfig(
        model="tiny",
        group_size=2,
        prompts_per_step=1,
        max_new_tokens=4,
        max_steps=2,
        eval_every=1,
        eval_start_step=3,
        eval_limit=1,
        kl_coef=0.0,
        no_save=True,
        out_dir=str(tmp_path / "deferred"),
    )
    run(config)
    lines = (tmp_path / "deferred" / "eval_log.jsonl").read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["step"] == 2


def test_run_with_zero_kl_does_not_load_reference_model(monkeypatch, tmp_path):
    _model, _tokenizer, calls = _patch_tiny_training(monkeypatch, tmp_path)
    config = GRPOConfig(
        model="tiny",
        group_size=2,
        prompts_per_step=1,
        max_new_tokens=4,
        max_steps=2,
        eval_every=1,
        eval_limit=1,
        kl_coef=0.0,
        no_save=True,
        out_dir=str(tmp_path / "zero_kl"),
    )
    result = run(config)
    assert result["total_steps"] == 2
    assert len(calls) == 1


def _tiny_model():
    return GPT2LMHeadModel(
        GPT2Config(vocab_size=40, n_positions=64, n_ctx=64, n_embd=16, n_layer=1, n_head=2, pad_token_id=0, eos_token_id=1)
    )


def test_select_groups_prefers_solved_then_informative_then_zero_variance():
    rewards = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # zero variance
            [0.0, -0.1, 0.0],  # informative, no solve
            [1.0, 0.0, 0.0],  # informative, contains solve
            [-0.1, -0.1, -0.1],  # zero variance
            [1.0, 1.0, 0.0],  # informative, contains solve
        ]
    )
    kept = grpo.select_groups(rewards, 3).tolist()
    assert set(kept[:2]) == {2, 4}
    assert kept[2] == 1
    assert grpo.select_groups(rewards, 4).tolist()[3] in {0, 3}
    assert grpo.select_groups(rewards, 5).tolist() == [0, 1, 2, 3, 4]
    assert grpo.select_groups(rewards, 9).tolist() == [0, 1, 2, 3, 4]


def test_grpo_step_with_oversample_keeps_prompts_per_step_groups():
    torch.manual_seed(2)
    model = _tiny_model()
    tokenizer = TinyTokenizer()
    config = GRPOConfig(group_size=2, prompts_per_step=2, oversample=3, max_new_tokens=4, kl_coef=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    puzzles = [Puzzle((1, 2), 3)] * (config.prompts_per_step * config.oversample)
    result = grpo_step(model, None, tokenizer, puzzles, config, optimizer, torch.device("cpu"))
    assert result["kept_groups"] == 2
    assert 0 <= result["informative_groups"] <= 6
    # every sampled group is informative, all solved with equal rewards or none solved with equal rewards
    assert result["informative_groups"] + result["zero_all_right"] + result["zero_all_wrong"] <= 6
    assert set(result["solve_by_n"]) == {"2"} and 0.0 <= result["solve_by_n"]["2"] <= 1.0
    assert set(result["all_wrong_by_n"]) == {"2"}
    assert result["all_wrong_by_n"]["2"] == round(result["zero_all_wrong"] / 6, 4)
    assert result["groups_by_level"] == {}  # unlabelled puzzles count in no level
    assert len(result["rewards"]) == 4
    assert torch.isfinite(torch.tensor(result["loss"]))


def test_chunked_generation_matches_unchunked_shapes():
    torch.manual_seed(3)
    model = _tiny_model()
    tokenizer = TinyTokenizer()
    puzzles = [Puzzle((1, 2), 3), Puzzle((3, 4), 7), Puzzle((5, 6), 11)]
    base = GRPOConfig(group_size=2, prompts_per_step=3, max_new_tokens=4)
    chunked = GRPOConfig(group_size=2, prompts_per_step=3, max_new_tokens=4, gen_batch_size=1)
    out_a = grpo._sample_batch(model, tokenizer, puzzles, base, torch.device("cpu"))
    out_b = grpo._sample_batch(model, tokenizer, puzzles, chunked, torch.device("cpu"))
    assert out_a[0].shape[0] == out_b[0].shape[0] == 6
    assert out_a[1].shape[0] == out_b[1].shape[0] == 6
    assert out_a[0].shape[1] == out_a[1].shape[1] and out_b[0].shape[1] == out_b[1].shape[1]
    assert len(out_b[4]) == 6 and out_a[5] == out_b[5]


def test_cross_chunk_padding_is_excluded_even_when_pad_equals_eos(monkeypatch):
    class PadIsEosTokenizer(TinyTokenizer):
        pad_token_id = 1
        eos_token_id = 1

    tokenizer = PadIsEosTokenizer()
    puzzles = [Puzzle((1, 2), 3), Puzzle((3, 4), 7)]
    config = GRPOConfig(group_size=1, prompts_per_step=2, max_new_tokens=4, gen_batch_size=1)
    encoded, _ = grpo._encode_prompts(tokenizer, puzzles, config, torch.device("cpu"))
    prompt_width = encoded["input_ids"].shape[1]
    # chunk 0 generated 4 tokens (no EOS); chunk 1 generated 2 and was padded with pad==eos to width 4
    completions = torch.tensor([[5, 6, 7, 8], [5, 6, 1, 1]])
    generated = torch.cat([encoded["input_ids"], completions], dim=1)
    finished_at = torch.tensor([4, 2])
    monkeypatch.setattr(grpo, "_generate_chunked", lambda *args, **kwargs: (generated, finished_at))
    _, attention, *_ = grpo._sample_batch(model=None, tokenizer=tokenizer, puzzles=puzzles, config=config, device=torch.device("cpu"))
    assert attention[:, prompt_width:].tolist() == [[1, 1, 1, 1], [1, 1, 0, 0]]


def test_malformed_reward_solved_applies_only_in_groups_with_a_correct_sample(monkeypatch):
    tokenizer = TinyTokenizer()
    puzzles = [Puzzle((1, 2), 3), Puzzle((3, 4), 7)]
    config = GRPOConfig(group_size=3, prompts_per_step=2, max_new_tokens=4, malformed_reward=0.0, malformed_reward_solved=-0.5)
    encoded, _ = grpo._encode_prompts(tokenizer, puzzles, config, torch.device("cpu"))
    generated = torch.cat([encoded["input_ids"].repeat_interleave(3, dim=0), torch.full((6, 4), 5)], dim=1)
    monkeypatch.setattr(grpo, "_generate_chunked", lambda *args, **kwargs: (generated, torch.full((6,), 4)))
    # group 0: correct, wrong, malformed; group 1: wrong, malformed, malformed (no correct sample)
    verdicts = iter([(1.0, True, False), (0.0, False, False), (-0.1, False, True), (0.0, False, False), (-0.1, False, True), (-0.1, False, True)])
    monkeypatch.setattr(grpo, "verify", lambda text, puzzle: types.SimpleNamespace(**dict(zip(("reward", "correct", "malformed"), next(verdicts)))))
    rewards = grpo._sample_batch(None, tokenizer, puzzles, config, torch.device("cpu"))[4]
    assert rewards.tolist() == [1.0, 0.0, -0.5, 0.0, 0.0, 0.0]


def test_overlong_penalty_ramps_over_the_buffer_before_the_cap(monkeypatch):
    tokenizer = TinyTokenizer()
    puzzles = [Puzzle((1, 2), 3)]
    config = GRPOConfig(group_size=4, prompts_per_step=1, max_new_tokens=8, overlong_buffer=4, overlong_coef=0.5)
    encoded, _ = grpo._encode_prompts(tokenizer, puzzles, config, torch.device("cpu"))
    generated = torch.cat([encoded["input_ids"].repeat_interleave(4, dim=0), torch.full((4, 8), 5)], dim=1)
    # lengths 3, 4 (penalty starts after 8 - 4 = 4 tokens), 6 (half the buffer) and 8 (the cap)
    monkeypatch.setattr(grpo, "_generate_chunked", lambda *args, **kwargs: (generated, torch.tensor([3, 4, 6, 8])))
    monkeypatch.setattr(grpo, "verify", lambda text, puzzle: types.SimpleNamespace(reward=1.0, correct=True, malformed=False))
    rewards = grpo._sample_batch(None, tokenizer, puzzles, config, torch.device("cpu"))[4]
    assert rewards.tolist() == [1.0, 1.0, 0.75, 0.5]
    off = grpo._sample_batch(None, tokenizer, puzzles, GRPOConfig(group_size=4, prompts_per_step=1, max_new_tokens=8), torch.device("cpu"))[4]
    assert off.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_overlong_correct_only_spares_wrong_and_truncated_samples(monkeypatch):
    tokenizer = TinyTokenizer()
    puzzles = [Puzzle((1, 2), 3)]
    config = GRPOConfig(group_size=3, prompts_per_step=1, max_new_tokens=8, overlong_buffer=4, overlong_coef=0.5,
                        malformed_reward=0.0, overlong_correct_only=True)
    encoded, _ = grpo._encode_prompts(tokenizer, puzzles, config, torch.device("cpu"))
    generated = torch.cat([encoded["input_ids"].repeat_interleave(3, dim=0), torch.full((3, 8), 5)], dim=1)
    monkeypatch.setattr(grpo, "_generate_chunked", lambda *args, **kwargs: (generated, torch.tensor([8, 8, 8])))
    # all at the cap: correct, wrong, truncated (malformed)
    verdicts = iter([(1.0, True, False), (0.0, False, False), (-0.1, False, True)])
    monkeypatch.setattr(grpo, "verify", lambda text, puzzle: types.SimpleNamespace(**dict(zip(("reward", "correct", "malformed"), next(verdicts)))))
    rewards = grpo._sample_batch(None, tokenizer, puzzles, config, torch.device("cpu"))[4]
    assert rewards.tolist() == [0.5, 0.0, 0.0]


def test_group_advantages_std_and_none():
    groups = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    centred = grpo.group_advantages(groups, "none")
    assert torch.allclose(centred[0], torch.tensor([0.75, -0.25, -0.25, -0.25]))
    assert torch.all(centred[1] == 0)
    z = grpo.group_advantages(groups, "std")
    assert torch.all(z[1] == 0)
    assert torch.allclose(z[0].mean(), torch.tensor(0.0), atol=1e-6)
    assert z[0][0] > centred[0][0]
    with pytest.raises(ValueError):
        grpo.group_advantages(groups, "bogus")


def test_pos_scale_damps_only_positive_advantages():
    groups = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [-0.1, 0.0, 0.0, 1.0]])
    for norm in ("none", "std"):
        plain = grpo.group_advantages(groups, norm)
        damped = grpo.group_advantages(groups, norm, pos_scale=0.1)
        assert torch.allclose(damped, torch.where(plain > 0, 0.1 * plain, plain))
        assert torch.equal(grpo.group_advantages(groups, norm, pos_scale=1.0), plain)
    assert torch.allclose(grpo.group_advantages(groups, "none", pos_scale=0.1)[0], torch.tensor([0.075, -0.25, -0.25, -0.25]))


class CharTokenizer(TinyTokenizer):
    """Exact per-character tokenizer, so prefix/suffix tokenization concatenates cleanly."""

    def encode(self, text, add_special_tokens=True):
        return [2 + (ord(char) % 30) for char in text]


def test_encode_prompts_aligns_shared_prefix_and_pads_in_the_middle():
    tokenizer = CharTokenizer()
    puzzles = [Puzzle((1, 2), 3), Puzzle((10, 20, 30), 60)]
    config = GRPOConfig(few_shot=0, pad_to_multiple=8)
    encoded, prefix_len = grpo._encode_prompts(tokenizer, puzzles, config, torch.device("cpu"))
    ids, mask = encoded["input_ids"], encoded["attention_mask"]
    assert prefix_len == len(tokenizer.encode("Using the numbers"))
    assert ids.shape[1] % 8 == 0
    assert torch.equal(ids[0, :prefix_len], ids[1, :prefix_len])
    assert bool(mask[:, :prefix_len].all()) and bool(mask[:, -1].all())
    assert not bool(mask[0].all())  # the shorter prompt has internal padding
    row = ids[0][mask[0].bool()].tolist()
    assert row == tokenizer.encode("".join(_split_prompt(puzzles[0], 0)))


def test_prefix_cache_logprobs_match_full_forward():
    torch.manual_seed(3)
    model = _tiny_model().eval()  # GPT2Config defaults to dropout>0, which breaks exact comparison
    prefix_len, width, prompt_width = 6, 20, 14
    ids = torch.randint(2, 40, (3, width))
    ids[:, :prefix_len] = ids[0, :prefix_len]
    mask = torch.ones_like(ids)
    mask[1, prefix_len : prefix_len + 3] = 0
    mask[2, prefix_len : prefix_len + 1] = 0
    ids[mask == 0] = 0

    def score(prefix):
        model.zero_grad(set_to_none=True)
        lp, cm, ent = grpo._completion_logprobs(model, ids, mask, prompt_width, 0.7, prefix)
        (lp * cm).sum().backward()
        grad = model.transformer.wte.weight.grad.clone()
        return lp.detach(), cm, ent, grad

    lp_full, cm_full, ent_full, grad_full = score(0)
    lp_pref, cm_pref, ent_pref, grad_pref = score(prefix_len)
    assert torch.equal(cm_full, cm_pref)
    assert torch.allclose(lp_full[cm_full], lp_pref[cm_pref], atol=1e-5)
    assert torch.allclose(ent_full[cm_full], ent_pref[cm_pref], atol=1e-5)
    assert torch.allclose(grad_full, grad_pref, atol=1e-5)


@pytest.mark.parametrize("arch", ["gpt2", "llama"])
@pytest.mark.parametrize("prefix_len", [0, 4])
def test_share_prompt_matches_per_row_logprobs_and_grads(arch, prefix_len):
    torch.manual_seed(5)
    if arch == "gpt2":
        model = _tiny_model().eval()
    else:
        from transformers import LlamaConfig, LlamaForCausalLM

        model = LlamaForCausalLM(
            LlamaConfig(vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                        num_key_value_heads=2, max_position_embeddings=64, pad_token_id=0, eos_token_id=1)
        ).eval()
    width, prompt_width = 18, 10
    prompts = torch.randint(2, 40, (3, prompt_width))
    prompts[:, :prefix_len] = prompts[0, :prefix_len]
    pmask = torch.ones_like(prompts)
    pmask[1, prefix_len : prefix_len + 2] = 0  # middle padding, as `_encode_prompts` lays prompts out
    prompts[pmask == 0] = 0
    rows = torch.tensor([0, 0, 0, 2, 1, 1, 2, 1])  # groups need not be contiguous (dropped rows, reordering)
    ids = torch.cat([prompts[rows], torch.randint(2, 40, (rows.numel(), width - prompt_width))], 1)
    mask = torch.cat([pmask[rows], torch.ones(rows.numel(), width - prompt_width, dtype=torch.long)], 1)
    mask[2, -3:] = 0  # right-padded completions
    mask[5, -5:] = 0
    ids[mask == 0] = 0

    def score(share):
        model.zero_grad(set_to_none=True)
        lp, cm, ent = grpo._completion_logprobs(model, ids, mask, prompt_width, 0.7, prefix_len, share_prompt=share)
        (lp * cm).sum().backward()
        grads = [p.grad.clone() for p in model.parameters() if p.grad is not None]
        return lp.detach(), cm, ent, grads

    lp_row, cm_row, ent_row, g_row = score(False)
    lp_sh, cm_sh, ent_sh, g_sh = score(True)
    assert torch.equal(cm_row, cm_sh)
    assert torch.allclose(lp_row[cm_row], lp_sh[cm_sh], atol=1e-5)
    assert torch.allclose(ent_row[cm_row], ent_sh[cm_sh], atol=1e-5)
    assert len(g_row) == len(g_sh)
    for a, b in zip(g_row, g_sh):
        assert torch.allclose(a, b, atol=1e-5)


def test_compile_layers_matches_eager_and_shares_graphs(monkeypatch):
    # compile_update (LOG r123): the compiled layers give the eager log-probs and gradients on the update's three
    # paths (plain, prefix cache, shared prompt), and the layers share one set of graphs, so the count of graphs
    # doesn't grow with the depth
    import torch._dynamo
    from torch._dynamo.utils import counters
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.cache_utils import DynamicCache

    for name in ("allow_unspec_int_on_nn_module", "recompile_limit"):  # `_compile_layers` sets them for the process
        monkeypatch.setattr(torch._dynamo.config, name, getattr(torch._dynamo.config, name))
    monkeypatch.setattr(DynamicCache, "update", DynamicCache.update)
    torch.manual_seed(7)
    width, prompt_width, prefix_len = 18, 10, 4
    prompts = torch.randint(2, 40, (3, prompt_width))
    prompts[:, :prefix_len] = prompts[0, :prefix_len]
    pmask = torch.ones_like(prompts)
    pmask[1, prefix_len : prefix_len + 2] = 0
    prompts[pmask == 0] = 0
    rows = torch.tensor([0, 0, 0, 2, 1, 1, 2, 1])
    ids = torch.cat([prompts[rows], torch.randint(2, 40, (rows.numel(), width - prompt_width))], 1)
    mask = torch.cat([pmask[rows], torch.ones(rows.numel(), width - prompt_width, dtype=torch.long)], 1)
    mask[2, -3:] = 0
    mask[5, -5:] = 0
    ids[mask == 0] = 0

    def score(model, prefix, share):
        model.zero_grad(set_to_none=True)
        lp, cm, _ = grpo._completion_logprobs(model, ids, mask, prompt_width, 0.7, prefix, share_prompt=share)
        (lp * cm).sum().backward()
        return lp.detach()[cm], [p.grad.clone() for p in model.parameters() if p.grad is not None]

    def graphs(layers):
        torch.manual_seed(5)
        model = LlamaForCausalLM(
            LlamaConfig(vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=layers, num_attention_heads=2,
                        num_key_value_heads=2, max_position_embeddings=64, pad_token_id=0, eos_token_id=1)
        ).eval()
        compiled = copy.deepcopy(model)
        torch._dynamo.reset()
        counters.clear()
        assert grpo._compile_layers(compiled, backend="aot_eager") == layers
        for prefix, share in ((0, False), (prefix_len, False), (prefix_len, True)):
            lp_eager, g_eager = score(model, prefix, share)
            lp_compiled, g_compiled = score(compiled, prefix, share)
            assert torch.allclose(lp_eager, lp_compiled, atol=1e-6)
            assert len(g_eager) == len(g_compiled)
            for a, b in zip(g_eager, g_compiled):
                assert torch.allclose(a, b, atol=1e-5)
        return counters["stats"]["unique_graphs"]

    try:
        assert graphs(2) == graphs(3)
    finally:
        torch._dynamo.reset()


def test_grpo_step_with_prefix_cache_path():
    torch.manual_seed(4)
    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=40, n_positions=512, n_ctx=512, n_embd=16, n_layer=1, n_head=2, pad_token_id=0, eos_token_id=1)
    )
    tokenizer = CharTokenizer()
    config = GRPOConfig(group_size=2, prompts_per_step=2, few_shot=0, max_new_tokens=4, kl_coef=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    result = grpo_step(model, None, tokenizer, [Puzzle((1, 2), 3), Puzzle((10, 20, 30), 60)], config, optimizer, torch.device("cpu"))
    assert torch.isfinite(torch.tensor(result["loss"]))


def test_length_sorted_token_micro_batches_give_the_same_gradient():
    """micro_batch_tokens regroups and trims rows; the loss (sum over tokens / global count) must not change."""
    torch.manual_seed(0)
    prompt_width, rows = 4, 7
    generated = torch.randint(2, 40, (rows, prompt_width + 9))
    attention = torch.ones_like(generated)
    for row, length in enumerate([9, 1, 5, 3, 9, 2, 6]):  # ragged, right-padded completions
        attention[row, prompt_width + length :] = 0
    advantages = torch.randn(rows)
    grads, base = [], _tiny_model().eval()  # no dropout, as for loaded models
    for extra in ({"micro_batch_size": 3}, {"micro_batch_tokens": 30}):
        model = copy.deepcopy(base)
        config = GRPOConfig(model="tiny", kl_coef=0.0, grad_clip=0.0, **extra)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        grpo._update(model, None, generated, attention, advantages, prompt_width, 0, config, optimizer, torch.device("cpu"), grpo.SINGLE)
        grads.append([p.grad.clone() for p in model.parameters()])
    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("extra", [{"micro_batch_size": 3}, {"micro_batch_tokens": 30}])
def test_share_group_prompt_gives_the_same_update_gradient(extra):
    torch.manual_seed(2)
    prompt_width, group = 5, 4
    prompts = torch.randint(2, 40, (2, prompt_width)).repeat_interleave(group, 0)
    prompts[:, :2] = prompts[0, :2]  # the batch-wide prefix
    generated = torch.cat([prompts, torch.randint(2, 40, (2 * group, 9))], 1)
    attention = torch.ones_like(generated)
    for row, length in enumerate([9, 1, 5, 3, 9, 2, 6, 4]):
        attention[row, prompt_width + length :] = 0
    advantages = torch.tensor([0.0, 1.0, -0.5, -0.5, 0.3, 0.0, -0.3, 0.0])
    base, grads = _tiny_model().eval(), []
    for share in (False, True):
        model = copy.deepcopy(base)
        config = GRPOConfig(model="tiny", kl_coef=0.0, grad_clip=0.0, skip_zero_advantage=True, share_group_prompt=share, **extra)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        grpo._update(model, None, generated, attention, advantages, prompt_width, 2, config, optimizer, torch.device("cpu"), grpo.SINGLE)
        grads.append([p.grad.clone() for p in model.parameters()])
    for a, b in zip(*grads):
        assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize(
    "extra",
    [
        {"micro_batch_size": 3},
        {"micro_batch_tokens": 30, "skip_zero_advantage": True, "share_group_prompt": True},
        {"micro_batch_tokens": 30, "share_group_prompt": True, "entropy_coef": 0.01, "tis_cap": 2.0, "kl_coef": 0.1},
    ],
)
def test_update_host_index_gives_the_same_update(extra):
    """update_host_index builds the micro-batches' indices on the host; the gradient, the logged sums and the
    replayed rows' nll are bit-identical, with shared prompts, constrained logits, replayed rows, KL and TIS."""
    torch.manual_seed(6)
    prompt_width, group = 5, 4
    prompts = torch.randint(2, 40, (2, prompt_width)).repeat_interleave(group, 0)
    prompts[:, :2] = prompts[0, :2]  # the batch-wide prefix
    generated = torch.cat([prompts, torch.randint(2, 40, (2 * group, 9))], 1)
    attention = torch.ones_like(generated)
    for row, length in enumerate([9, 1, 5, 3, 9, 2, 6, 4]):
        attention[row, prompt_width + length :] = 0
    advantages = torch.tensor([0.0, 1.0, -0.5, -0.5, 0.3, 0.0, -0.3, 0.0])
    replay_ids, replay_attention, replay_width = _ragged_batch(4, [6, 1, 4], prompt_width=6)
    rng = np.random.default_rng(6)

    def allowed_for(ids, width):  # every other position constrained to its label and three other ids
        return [
            [tuple(sorted({int(ids[row, width + j]), *rng.integers(2, 40, 3).tolist()})) if j % 2 == 0 else None
             for j in range(ids.shape[1] - width)]
            for row in range(ids.shape[0])
        ]

    allowed, replay_allowed = allowed_for(generated, prompt_width), allowed_for(replay_ids, replay_width)
    tis = "tis_cap" in extra
    sampler_lp = torch.randn(generated.shape[0], 9) * 0.1 - 2.0 if tis else None
    pg_skip = torch.rand(generated.shape[0], 9) < 0.2 if tis else None
    base = _tiny_model().eval()
    ref = copy.deepcopy(base)
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(0.01 * torch.randn_like(p))
    runs = []
    for on in (False, True):
        model = copy.deepcopy(base)
        config = GRPOConfig(model="tiny", **{"kl_coef": 0.0, "grad_clip": 0.0, "sil_coef": 0.5, **extra}, update_host_index=on)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        replayed = grpo._ReplayBatch(replay_ids, replay_attention, replay_width, 0, replay_allowed)
        sums = grpo._update(model, ref, generated, attention, advantages, prompt_width, 2, config, optimizer, torch.device("cpu"),
                            grpo.SINGLE, allowed, sampler_lp, replayed, None, pg_skip)
        runs.append(([p.grad.clone() for p in model.parameters()], sums, replayed.nll))
    (grads_off, sums_off, nll_off), (grads_on, sums_on, nll_on) = runs
    assert all(torch.equal(a, b) for a, b in zip(grads_off, grads_on))
    assert any(g.abs().max() > 0 for g in grads_on)
    for a, b in zip(sums_off, sums_on):
        assert (a is None and b is None) or torch.equal(torch.as_tensor(a), torch.as_tensor(b))
    assert nll_off == nll_on and nll_on > 0


def _capture_runs(share: bool, **steps):
    """Two updates eager and two with update_capture (its bucket steps from `steps`) on the same tiny batch: per run
    and update the gradients, the replayed rows' nll and the .grad storage; and the capture's stats."""
    torch.manual_seed(7)
    prompt_width, group = 5, 4
    prompts = torch.randint(2, 40, (2, prompt_width)).repeat_interleave(group, 0)
    prompts[:, :2] = prompts[0, :2]  # the batch-wide prefix
    generated = torch.cat([prompts, torch.randint(2, 40, (2 * group, 9))], 1)
    attention = torch.ones_like(generated)
    for row, length in enumerate([9, 1, 5, 3, 9, 2, 6, 4]):
        attention[row, prompt_width + length :] = 0
    advantages = torch.tensor([0.0, 1.0, -0.5, -0.5, 0.3, 0.0, -0.3, 0.0])
    replay_ids, replay_attention, replay_width = _ragged_batch(4, [6, 1, 4], prompt_width=6)
    base = _tiny_model().eval()
    runs = []
    for on in (False, True):
        model = copy.deepcopy(base)
        config = GRPOConfig(model="tiny", kl_coef=0.0, grad_clip=0.0, sil_coef=0.5, micro_batch_tokens=30, skip_zero_advantage=True,
                            share_group_prompt=share, update_host_index=True, update_capture=on, **steps)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        updates = []
        for _ in range(2):
            replayed = grpo._ReplayBatch(replay_ids, replay_attention, replay_width, 0, None)
            grpo._update(model, None, generated, attention, advantages, prompt_width, 2, config, optimizer, torch.device("cpu"), grpo.SINGLE,
                         None, None, replayed)
            updates.append(([p.grad.clone() for p in model.parameters()], replayed.nll, [p.grad.data_ptr() for p in model.parameters()]))
        runs.append(updates)
    return runs, dict(grpo._CAPTURES[model].stats)


def _same_updates(runs) -> None:
    for (grads_off, nll_off, _), (grads_on, nll_on, _) in zip(*runs):
        assert all(torch.allclose(a, b, rtol=1e-5, atol=1e-6) for a, b in zip(grads_off, grads_on))
        assert any(g.abs().max() > 0 for g in grads_on)
        assert nll_on == pytest.approx(nll_off, rel=1e-5) and nll_on > 0


@pytest.mark.parametrize("share", [False, True])
def test_update_capture_gives_the_same_update(share):
    """update_capture (LOG r125) on CPU runs its eager stand-in with the same padded shapes, bound .grad tensors and
    serial guard; over two updates the gradient and the replayed rows' nll match the eager update's, and the bound
    gradients keep their storage."""
    runs, stats = _capture_runs(share)
    _same_updates(runs)
    assert runs[1][0][2] == runs[1][1][2]
    assert stats["fallbacks"] == 0 and stats["keys"] >= 2 and stats["replays"] >= 4 and stats["resets"] == 0
    assert 0 < stats["real_tokens"] <= stats["bucket_tokens"] and stats["real_groups"] <= stats["bucket_groups"]


@pytest.mark.parametrize("share", [False, True])
def test_update_capture_finer_buckets_give_the_same_update_with_less_padding(share):
    """update_capture's bucket steps (LOG r127): widths in steps of 16, rows of 8 and groups of 1 give the eager
    update's gradient and nll, and pad less than the default buckets (the tiny batch is narrower than 64)."""
    _, coarse = _capture_runs(share)
    runs, fine = _capture_runs(share, update_capture_width_step=16, update_capture_row_step=8, update_capture_group_step=1)
    _same_updates(runs)
    assert fine["fallbacks"] == 0 and fine["real_tokens"] == coarse["real_tokens"] and fine["bucket_tokens"] < coarse["bucket_tokens"]
    assert fine["real_groups"] == fine["bucket_groups"] == coarse["real_groups"]
    assert grpo._capture_rows(65) == 80 and grpo._capture_rows(65, 8) == 72 and grpo._capture_rows(64, 8) == 64


def test_update_capture_runs_the_compiled_layers(monkeypatch):
    """compile_update with update_capture (LOG 11-25): the captured body runs the compiled layers (here aot_eager, the
    CPU stand-in) and gives the eager captured update's gradients, with or without shared prompts."""
    import torch._dynamo
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.cache_utils import DynamicCache

    for name in ("allow_unspec_int_on_nn_module", "recompile_limit"):  # `_compile_layers` sets them for the process
        monkeypatch.setattr(torch._dynamo.config, name, getattr(torch._dynamo.config, name))
    monkeypatch.setattr(DynamicCache, "update", DynamicCache.update)
    torch.manual_seed(9)
    prompt_width, group = 5, 4
    prompts = torch.randint(2, 40, (2, prompt_width)).repeat_interleave(group, 0)
    prompts[:, :2] = prompts[0, :2]
    generated = torch.cat([prompts, torch.randint(2, 40, (2 * group, 9))], 1)
    attention = torch.ones_like(generated)
    for row, length in enumerate([9, 1, 5, 3, 9, 2, 6, 4]):
        attention[row, prompt_width + length :] = 0
    advantages = torch.tensor([0.0, 1.0, -0.5, -0.5, 0.3, 0.2, -0.3, 0.1])
    base = LlamaForCausalLM(
        LlamaConfig(vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                    num_key_value_heads=2, max_position_embeddings=64, pad_token_id=0, eos_token_id=1)
    ).eval()
    try:
        for share in (False, True):
            grads = []
            for compiled in (False, True):
                model = copy.deepcopy(base)
                if compiled:
                    torch._dynamo.reset()
                    grpo._compile_layers(model, backend="aot_eager")
                config = GRPOConfig(model="tiny", kl_coef=0.0, grad_clip=0.0, micro_batch_tokens=30, share_group_prompt=share,
                                    update_host_index=True, update_capture=True, compile_update=compiled)
                optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
                grpo._update(model, None, generated, attention, advantages, prompt_width, 2, config, optimizer, torch.device("cpu"),
                             grpo.SINGLE)
                assert grpo._CAPTURES[model].compiled == compiled and grpo._CAPTURES[model].stats["fallbacks"] == 0
                grads.append([p.grad.clone() for p in model.parameters()])
            assert any(g.abs().max() > 0 for g in grads[1])
            assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(*grads))
    finally:
        torch._dynamo.reset()


def test_update_capture_compiled_body_builds_masks_as_in_a_capture(monkeypatch):
    """compile_update with update_capture (LOG 2026-11-26): the captured body's every pass (the eager warm-up as well
    as the capture) runs transformers' mask code as a capture would (`is_tracing` true, explicit masks), so the
    compiled layers see the same inputs in both and do not recompile inside the capture; without compile_update and
    outside the body the mask code is untouched. Both mask paths give the same hidden states."""
    from transformers import LlamaConfig, LlamaForCausalLM, masking_utils

    seen = []
    original = grpo._hidden

    def hidden(*args):
        seen.append(masking_utils.is_tracing())
        return original(*args)

    monkeypatch.setattr(grpo, "_hidden", hidden)
    torch.manual_seed(3)
    model = LlamaForCausalLM(
        LlamaConfig(vocab_size=40, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                    num_key_value_heads=2, max_position_embeddings=64, pad_token_id=0, eos_token_id=1)
    ).eval()
    ids = torch.randint(2, 40, (4, 12))
    ids[:, :3] = ids[0, :3]
    mask = torch.ones_like(ids)
    mask[1, 9:] = 0
    outs = []
    for compiled in (False, True):
        capture = grpo._UpdateCapture(model, torch.device("cpu"), 64, compiled=compiled)
        e = capture._entry(model, ("prefix", 3, 5, 4, 12, 0, False, torch.get_autocast_dtype("cpu")), ids, mask, None, None)
        e.ids.copy_(ids)
        e.mask.copy_(mask)
        outs.append(e.run())
        assert not masking_utils.is_tracing()
    assert seen == [False, True]
    assert torch.allclose(outs[0], outs[1], atol=1e-5)


def test_update_capture_refuses_a_backward_out_of_order():
    torch.manual_seed(8)
    model = _tiny_model()
    capture = grpo._UpdateCapture(model, torch.device("cpu"), 64)
    capture.bind_grads()
    ids = torch.randint(2, 40, (3, 6))
    mask = torch.ones_like(ids)
    index = types.SimpleNamespace(groups=None)
    first = capture(model, ids, mask, 2, 0, False, index)
    second = capture(model, ids, mask, 2, 0, False, index)
    assert first.shape == second.shape == (3, 3, model.config.hidden_size)
    with pytest.raises(RuntimeError, match="its own forward"):
        first.sum().backward()
    second.sum().backward(retain_graph=True)
    assert any(g.abs().max() > 0 for g in capture.grads)
    with pytest.raises(RuntimeError, match="its own forward"):
        second.sum().backward()
    capture.check_bound()
    model.transformer.wte.weight.grad = None
    with pytest.raises(RuntimeError, match="replaced"):
        capture.check_bound()


def test_update_capture_needs_update_host_index(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    config = GRPOConfig(model="tiny", micro_batch_tokens=30, update_capture=True, out_dir=str(tmp_path / "run"))
    with pytest.raises(ValueError, match="update_capture needs"):
        run(config)
    config = GRPOConfig(model="tiny", update_capture_width_step=0, out_dir=str(tmp_path / "run2"))
    with pytest.raises(ValueError, match="update_capture's steps"):
        run(config)


def test_update_part_timers_leave_the_gradient_and_log_each_part():
    torch.manual_seed(3)
    prompt_width, rows = 4, 6
    generated = torch.randint(2, 40, (rows, prompt_width + 7))
    attention = torch.ones_like(generated)
    for row, length in enumerate([7, 1, 5, 3, 7, 2]):
        attention[row, prompt_width + length :] = 0
    advantages = torch.randn(rows)
    base, grads, timed = _tiny_model().eval(), [], None
    for parts in (None, {"_t": 0.0}):
        model = copy.deepcopy(base)
        config = GRPOConfig(model="tiny", kl_coef=0.0, grad_clip=1.0, micro_batch_size=2, time_update_parts=parts is not None)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        grpo._update(
            model, None, generated, attention, advantages, prompt_width, 0, config, optimizer, torch.device("cpu"), grpo.SINGLE, parts=parts
        )
        grads.append([p.grad.clone() for p in model.parameters()])
        timed = parts
    for a, b in zip(*grads):
        assert torch.equal(a, b)
    assert timed["n_micro"] == 3
    for name in ("setup", "micro_setup", "fwd_body", "fwd_head", "loss", "bwd", "sil", "lm", "clip", "opt"):
        assert timed["t_part_" + name] >= 0.0


@pytest.mark.parametrize("extra", [{"micro_batch_size": 3}, {"micro_batch_tokens": 30}])
def test_skipping_zero_advantage_rows_gives_the_same_gradient(extra):
    torch.manual_seed(1)
    prompt_width, rows = 4, 8
    generated = torch.randint(2, 40, (rows, prompt_width + 9))
    attention = torch.ones_like(generated)
    for row, length in enumerate([9, 1, 5, 3, 9, 2, 6, 4]):
        attention[row, prompt_width + length :] = 0
    base = _tiny_model().eval()
    for advantages in (torch.tensor([0.0, 0.0, 1.2, -1.2, 0.0, 0.0, 0.7, -0.7]), torch.zeros(rows)):
        grads = []
        for skip in (False, True):
            model = copy.deepcopy(base)
            config = GRPOConfig(model="tiny", kl_coef=0.0, grad_clip=0.0, skip_zero_advantage=skip, **extra)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
            grpo._update(model, None, generated, attention, advantages, prompt_width, 0, config, optimizer, torch.device("cpu"), grpo.SINGLE)
            grads.append([p.grad.clone() for p in model.parameters()])
        for a, b in zip(*grads):
            assert torch.allclose(a, b, atol=1e-6)


def test_grpo_step_logs_each_levels_groups_solves_and_informative_share():
    torch.manual_seed(2)
    model = _tiny_model()
    config = GRPOConfig(group_size=2, prompts_per_step=4, max_new_tokens=4, kl_coef=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    puzzles = [Puzzle((1, 2), 3, level="L1")] * 3 + [Puzzle((1, 2), 3, level="M2")]
    result = grpo_step(model, None, TinyTokenizer(), puzzles, config, optimizer, torch.device("cpu"))
    assert result["groups_by_level"] == {"L1": 3, "M2": 1}
    # TinyTokenizer answers right on even rows only, so every group is half solved and informative
    assert result["solve_by_level"] == {"L1": 0.5, "M2": 0.5}
    assert result["informative_by_level"] == {"L1": 1.0, "M2": 1.0}
    assert result["all_wrong_by_level"] == {"L1": 0.0, "M2": 0.0}


def test_level_bandit_favours_informative_levels_above_a_floor_and_lags_two_steps():
    config = GRPOConfig(train_mix="ladder", level_bandit=True, level_bandit_floor=0.05)
    bandit = grpo._LevelBandit(("L1", "L2", "L3"), config)
    assert bandit.probs_for(1) == bandit.probs_for(2) == [1 / 3] * 3
    info = {"groups_by_level": {"L1": 30, "L2": 30}, "informative_by_level": {"L1": 0.1, "L2": 0.9}}
    bandit.update(1, info)
    probs = bandit.probs_for(3)
    assert probs == bandit.probs[1] and bandit.probs_for(2) == [1 / 3] * 3
    assert math.isclose(sum(probs), 1.0) and min(probs) >= 0.05
    assert probs[2] > probs[1] > probs[0]  # never sampled, then mostly informative, then mostly flat
    info = {"groups_by_level": {"L1": 30, "L2": 30, "L3": 4}, "informative_by_level": {"L1": 0.1, "L2": 0.9, "L3": 0.0}}
    for step in range(2, 40):  # L3, now sampled at the floor, is never informative
        bandit.update(step, info)
    assert sorted(bandit.probs) == [37, 38, 39]
    probs = bandit.probs_for(41)
    assert probs[1] > probs[0] and probs[1] > probs[2] and math.isclose(min(probs), 0.05, abs_tol=0.02)
    copy_ = grpo._LevelBandit(("L1", "L2", "L3"), config)
    copy_.load_state_dict(bandit.state_dict())
    assert copy_.probs_for(41) == probs and copy_.count == bandit.count


def test_level_bandit_draws_levels_by_the_given_shares():
    config = GRPOConfig(train_mix="ladder", level_bandit=True, prompts_per_step=400)
    stream, easy = grpo._train_streams(config)
    assert isinstance(stream, list) and len(stream) == 6
    puzzles = grpo._draw_puzzles(config, 1, __import__("random").Random(0), stream, easy, [0.0, 0.5, 0, 0, 0, 0.5])
    counts = Counter(p.level for p in puzzles)
    assert set(counts) == {"L2", "L6"} and 150 < counts["L2"] < 250


@pytest.mark.parametrize("prefetch", [False, True])
def test_level_bandit_trains_logs_its_shares_and_refuses_other_mixes(monkeypatch, tmp_path, prefetch):
    _patch_tiny_training(monkeypatch, tmp_path)
    common = dict(model="tiny", group_size=2, prompts_per_step=2, max_new_tokens=4, max_steps=4, eval_every=10,
                  eval_limit=1, kl_coef=0.0, no_save=True, prefetch_puzzle_draw=prefetch)
    run(GRPOConfig(**common, train_mix="ladder", level_bandit=True, out_dir=str(tmp_path / "on")))
    rows = [json.loads(x) for x in (tmp_path / "on" / "train_log.jsonl").read_text().splitlines()]
    assert [sorted(r["level_probs"]) for r in rows] == [["L1", "L2", "L3", "L4", "L5", "L6"]] * 4
    assert rows[0]["level_probs"] == rows[1]["level_probs"] == {name: 0.1667 for name in rows[0]["level_probs"]}
    assert rows[2]["level_probs"] != rows[0]["level_probs"]  # step 3 draws with step 1's update
    assert all(sum(r["groups_by_level"].values()) == 2 for r in rows)
    with pytest.raises(ValueError, match="level_bandit"):
        run(GRPOConfig(**common, level_bandit=True, out_dir=str(tmp_path / "bad")))


def test_level_bandit_state_carries_through_a_resume(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    config = GRPOConfig(model="tiny", group_size=2, prompts_per_step=2, max_new_tokens=4, max_steps=4, eval_every=10,
                        eval_limit=1, kl_coef=0.0, no_save=True, train_mix="ladder", level_bandit=True,
                        resume_dir=str(tmp_path / "resume"), resume_every_s=1e-9, out_dir=str(tmp_path / "run"))
    real_step, calls, saved = grpo.grpo_step, [], []

    def preempted_step(*args, **kwargs):
        calls.append(True)
        if len(calls) == 4:
            saved.append(torch.load(tmp_path / "resume" / "state.pt", weights_only=False)["level_bandit"])
            raise KeyboardInterrupt("preempted")
        return real_step(*args, **kwargs)

    monkeypatch.setattr(grpo, "grpo_step", preempted_step)
    with pytest.raises(KeyboardInterrupt):
        run(config)
    assert sorted(saved[0]["probs"]) == [1, 2, 3]
    monkeypatch.setattr(grpo, "grpo_step", real_step)
    run(config)
    rows = [json.loads(x) for x in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [1, 2, 3, 4]
    # step 4 drew with the shares saved after step 2
    assert list(rows[3]["level_probs"].values()) == [round(x, 4) for x in saved[0]["probs"][2]]


def test_flat_wrong_advantages_set_only_flat_unsolved_groups():
    groups = torch.tensor([[0.4, 0.4, 0.4], [1.0, 1.0, 1.0], [1.0, 0.4, 0.4], [0.0, 0.0, 0.0]])
    plain = grpo.group_advantages(groups, "none")
    assert torch.equal(grpo.flat_wrong_advantages(groups, plain, 0.0), plain)
    out = grpo.flat_wrong_advantages(groups, plain, -0.1)
    assert torch.allclose(out[0], torch.full((3,), -0.1)) and torch.allclose(out[3], torch.full((3,), -0.1))
    assert torch.equal(out[1], plain[1]) and torch.equal(out[2], plain[2])


def test_flat_wrong_adv_trains_and_refuses_a_positive_value(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    common = dict(model="tiny", group_size=2, prompts_per_step=1, max_new_tokens=4, max_steps=2, eval_every=10,
                  eval_limit=1, kl_coef=0.0, no_save=True, skip_zero_advantage=True)
    run(GRPOConfig(**common, flat_wrong_adv=-0.1, out_dir=str(tmp_path / "on")))
    with pytest.raises(ValueError, match="flat_wrong_adv"):
        run(GRPOConfig(**common, flat_wrong_adv=0.1, out_dir=str(tmp_path / "bad")))


def test_skip_zero_advantage_refuses_a_kl_term(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    config = GRPOConfig(model="tiny", kl_coef=0.02, skip_zero_advantage=True, out_dir=str(tmp_path / "run"))
    with pytest.raises(ValueError, match="skip_zero_advantage"):
        run(config)


def test_malformed_reward_until_switches_to_the_verifier_reward(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    seen = []
    step = grpo.grpo_step

    def recording_step(model, ref_model, tokenizer, puzzles, config, *args):
        seen.append(config.malformed_reward)
        return step(model, ref_model, tokenizer, puzzles, config, *args)

    monkeypatch.setattr(grpo, "grpo_step", recording_step)
    common = dict(model="tiny", group_size=2, prompts_per_step=1, max_new_tokens=4, max_steps=3, eval_every=10,
                  eval_limit=1, kl_coef=0.0, no_save=True)
    run(GRPOConfig(**common, malformed_reward=0.0, malformed_reward_until=3, out_dir=str(tmp_path / "until")))
    assert seen == [0.0, 0.0, None]
    with pytest.raises(ValueError, match="malformed_reward_until"):
        run(GRPOConfig(**common, malformed_reward_until=3, out_dir=str(tmp_path / "bad")))


def test_run_resumes_from_saved_state_after_an_interruption(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    config = GRPOConfig(
        model="tiny",
        group_size=2,
        prompts_per_step=1,
        max_new_tokens=4,
        max_steps=4,
        eval_every=1,
        eval_limit=1,
        kl_coef=0.0,
        no_save=True,
        sample_every=1,
        resume_dir=str(tmp_path / "resume"),
        resume_every_s=1e-9,
        out_dir=str(tmp_path / "run"),
    )
    real_step = grpo.grpo_step
    calls = []

    def preempted_step(*args, **kwargs):
        calls.append(True)
        if len(calls) == 3:
            raise KeyboardInterrupt("preempted")
        return real_step(*args, **kwargs)

    monkeypatch.setattr(grpo, "grpo_step", preempted_step)
    with pytest.raises(KeyboardInterrupt):
        run(config)
    resumed_calls = []
    monkeypatch.setattr(grpo, "grpo_step", lambda *a, **k: resumed_calls.append(True) or real_step(*a, **k))
    result = run(config)
    assert len(resumed_calls) == 2  # steps 3 and 4 only
    steps = [json.loads(x)["step"] for x in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()]
    evals = [json.loads(x)["step"] for x in (tmp_path / "run" / "eval_log.jsonl").read_text().splitlines()]
    samples = {json.loads(x)["step"] for x in (tmp_path / "run" / "samples.jsonl").read_text().splitlines()}
    assert steps == evals == [1, 2, 3, 4]
    assert samples == {1, 2, 3, 4}
    assert result["total_steps"] == 4


class VLLMRollout:  # stands in for rlvr_speedrun.vllm_rollout.VLLMRollout (grpo._is_vllm checks the class name)
    def __init__(self):
        self.calls = []

    def generate(self, encoded, n, temperature, max_tokens, pad_id, puzzles=None, think_budget=0):
        self.calls.append((n, temperature))
        ids = encoded["input_ids"].repeat_interleave(n, dim=0)
        completion = torch.full((ids.shape[0], 2), 5, dtype=torch.long)
        return torch.cat([ids, completion], dim=1), torch.full((ids.shape[0],), 2, dtype=torch.long)


def test_sampled_ladder_eval_scores_every_sample_and_weighs_levels_equally():
    # TinyTokenizer decodes even rows to a correct "1 + 2" and odd rows to a wrong "1 + 1"
    puzzles = [Puzzle((1, 2), 3, level="L1"), Puzzle((1, 2), 3, level="L1"), Puzzle((1, 2), 3, level="L2")]
    engine = VLLMRollout()
    config = GRPOConfig(model="tiny", eval_samples=2, eval_batch_size=8, max_new_tokens=4)
    result = grpo._evaluate(_tiny_model(), TinyTokenizer(), puzzles, config, torch.device("cpu"), engine)
    assert engine.calls == [(2, 1.0)]
    assert result["n"] == 6 and result["pass_rate"] == 0.5
    assert result["pass_by_level"] == {"L1": 0.5, "L2": 0.5}
    assert result["ladder_score"] == 0.5
    assert (result["truncated_rate"], result["len_mean"], result["len_p90"]) == (0.0, 2.0, 2.0)  # 2 of max_new_tokens 4
    greedy = grpo._evaluate(_tiny_model(), TinyTokenizer(), puzzles, GRPOConfig(model="tiny", eval_batch_size=8), torch.device("cpu"), engine)
    assert engine.calls[-1] == (1, 0.0)
    assert greedy["pass_by_level"] == {"L1": 0.5, "L2": 1.0} and greedy["ladder_score"] == 0.75


def test_ladder_eval_set_is_truncated_per_level(tmp_path):
    path = tmp_path / "ladder.jsonl"
    rows = [Puzzle((1, 2), 3, level=lv).to_dict() for lv in ["L1"] * 5 + ["L2"] * 5]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    kept = grpo._load_eval_set(GRPOConfig(model="tiny", eval_set=str(path), eval_limit=4))
    assert [p.level for p in kept] == ["L1", "L1", "L2", "L2"]


def test_partial_credit_rewards_right_numbers_and_closeness_only_for_wrong_answers():
    from rlvr_speedrun.countdown import verify

    puzzle = Puzzle((3, 7, 8, 2), 26)
    credit = lambda text: grpo.partial_credit(verify(text, puzzle), puzzle)  # noqa: E731
    assert credit("<answer>8 * 2 + 7 + 3</answer>") == 0.0  # correct: the verifier's 1.0 is the reward
    assert credit("no answer") == 0.0
    assert credit("<answer>8 * 3 + 7 - 2</answer>") > credit("<answer>8 * 3 + 7 - 2 + 5 + 5</answer>")  # extra numbers
    assert credit("<answer>8 * 3 + 7 - 2</answer>") > credit("<answer>8 * 3 + 2 - 7</answer>")  # 29 is closer to 26 than 19
    assert credit("<answer>26</answer>") == 0.0  # writing the target is not close to solving it
    assert credit("<answer>8</answer>") == 0.0  # nor is writing one of the numbers
    assert credit("<answer>8 * 3 + 7</answer>") == 0.25 * 3 / 4  # partial numbers: overlap only, no closeness
    assert credit("<answer>8 * 3 + 7</answer>") < 0.5 <= credit("<answer>8 + 3 + 7 + 2</answer>")  # using every number pays most


def test_process_credit_counts_legal_chained_moves_in_think_only():
    puzzle = Puzzle((3, 7, 8, 2), 26)
    credit = lambda text: grpo.process_credit(text, puzzle)  # noqa: E731
    assert credit("<answer>8 * 2 + 7 + 3</answer>") == 0.0  # no steps written
    assert credit("8*2=16. 16+7=23. 23+3=26.</think><answer>8*2+7+3</answer>") == 1.0
    assert credit("8*2=<<8*2=16>>16 then 16+7=<<16+7=23>>23</think>") == 2 / 3  # GSM8K annotations count once
    assert credit("14/2=<<14/2=7>>7.</think>") == 0.0  # 14 is not a puzzle number
    assert credit("8*2=17. 16+7=23.</think>") == 0.0  # wrong arithmetic ends the chain
    assert credit("8*2=16. 8+3=11.</think>") == 1 / 3  # the 8 is used up
    assert credit("3-7=-4. 8/3=2.</think>") == 1 / 3  # inexact division is illegal
    assert credit("</think><answer>x</answer> 8*2=16 16+7=23 23+3=26") == 0.0  # only <think> counts
    assert grpo.process_credit("3+8=11.", Puzzle((3, 7, 8, 2), 26, ops="-*")) == 0.0  # operator not allowed


def test_cov_clip_stops_gradient_only_through_the_highest_covariance_tokens():
    lp = torch.tensor([-0.1, -3.0, -0.2, -2.0], requires_grad=True)
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0])
    # covariances: confident + positive (token 0) and unlikely + negative (token 3) are largest
    out = grpo._cov_clip(lp, adv, 0.5)
    (out * adv).sum().backward()
    assert lp.grad.tolist() == [0.0, 1.0, -1.0, 0.0]
    assert torch.equal(out.detach(), lp.detach())


def test_lr_schedule_warms_up_then_decays_over_the_time_budget():
    base = dict(lr=1e-6, time_budget_s=1000.0, lr_final_frac=0.1)
    assert grpo.lr_at(GRPOConfig(**base), 500.0) == 1e-6
    cosine = GRPOConfig(**base, lr_schedule="cosine", lr_warmup_s=100.0)
    assert grpo.lr_at(cosine, 0.0) == 0.0
    assert grpo.lr_at(cosine, 50.0) == pytest.approx(0.5e-6)
    assert grpo.lr_at(cosine, 100.0) == pytest.approx(1e-6)
    assert grpo.lr_at(cosine, 550.0) == pytest.approx(0.55e-6)
    assert grpo.lr_at(cosine, 1000.0) == pytest.approx(0.1e-6)
    assert grpo.lr_at(cosine, 2000.0) == pytest.approx(0.1e-6)
    linear = GRPOConfig(**base, lr_schedule="linear")
    assert grpo.lr_at(linear, 250.0) == pytest.approx(0.775e-6)
    with pytest.raises(ValueError):
        grpo.lr_at(GRPOConfig(lr_schedule="cosine"), 0.0)  # no time budget to decay over
    with pytest.raises(ValueError):
        grpo.lr_at(GRPOConfig(lr_schedule="step"), 0.0)


def test_run_with_lr_schedule_sets_and_logs_the_learning_rate(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    common = dict(model="tiny", group_size=2, prompts_per_step=1, max_new_tokens=4, max_steps=3, eval_every=10,
                  eval_limit=1, kl_coef=0.0, no_save=True)
    run(GRPOConfig(**common, lr_schedule="linear", time_budget_s=1e6, out_dir=str(tmp_path / "sched")))
    rows = [json.loads(line) for line in (tmp_path / "sched" / "train_log.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and all(0.99e-6 < row["lr"] <= 1e-6 for row in rows)
    run(GRPOConfig(**common, out_dir=str(tmp_path / "const")))
    rows = [json.loads(line) for line in (tmp_path / "const" / "train_log.jsonl").read_text().splitlines()]
    assert all("lr" not in row for row in rows)


def test_budget_steps_counts_the_budget_and_the_lr_schedule_in_steps(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    common = dict(model="tiny", group_size=2, prompts_per_step=1, max_new_tokens=4, max_steps=10, eval_every=100,
                  eval_limit=1, kl_coef=0.0, no_save=True, lr_schedule="linear", lr_final_frac=0.1)
    # a 300-s budget counted as 3 steps: the run stops after step 3 however long the steps take
    result = run(GRPOConfig(**common, time_budget_s=300.0, budget_steps=3, out_dir=str(tmp_path / "steps")))
    rows = [json.loads(line) for line in (tmp_path / "steps" / "train_log.jsonl").read_text().splitlines()]
    evals = [json.loads(line) for line in (tmp_path / "steps" / "eval_log.jsonl").read_text().splitlines()]
    assert result["total_steps"] == 3 and [row["step"] for row in rows] == [1, 2, 3]
    assert [row["lr"] for row in rows] == pytest.approx([1e-6, 0.7e-6, 0.4e-6])  # lr at 0, 100 and 200 s of 300
    assert [row["clock_s"] for row in rows] == pytest.approx([100.0, 200.0, 300.0])
    assert [(e["step"], e["clock_s"]) for e in evals] == [(3, pytest.approx(300.0))]
    # max_steps still stops a run first, on the same schedule
    run(GRPOConfig(**{**common, "max_steps": 2}, time_budget_s=300.0, budget_steps=3, out_dir=str(tmp_path / "early")))
    rows = [json.loads(line) for line in (tmp_path / "early" / "train_log.jsonl").read_text().splitlines()]
    assert [row["lr"] for row in rows] == pytest.approx([1e-6, 0.7e-6])
    with pytest.raises(ValueError, match="budget_steps"):
        run(GRPOConfig(**common, time_budget_s=300.0, budget_steps=-1, out_dir=str(tmp_path / "bad")))


def test_budget_steps_time_stop_also_stops_a_step_capped_run_at_its_time_budget(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    common = dict(model="tiny", group_size=2, prompts_per_step=1, max_new_tokens=4, max_steps=10, eval_every=100,
                  eval_limit=1, kl_coef=0.0, no_save=True, time_budget_s=1e-6, budget_steps=3)
    # every step outlasts a 1-us budget: by default the run still takes its 3 steps; with the time stop it ends
    # after step 1, with its final eval there
    assert run(GRPOConfig(**common, out_dir=str(tmp_path / "off")))["total_steps"] == 3
    assert run(GRPOConfig(**common, budget_steps_time_stop=True, out_dir=str(tmp_path / "on")))["total_steps"] == 1
    evals = [json.loads(line) for line in (tmp_path / "on" / "eval_log.jsonl").read_text().splitlines()]
    assert [e["step"] for e in evals] == [1]
    with pytest.raises(ValueError, match="budget_steps_time_stop"):
        run(GRPOConfig(**{**common, "budget_steps": 0}, budget_steps_time_stop=True, out_dir=str(tmp_path / "bad")))


def test_entropy_bonus_raises_the_policy_entropy_on_a_step_without_advantages():
    generated, attention, prompt_width = _ragged_batch(3, [7, 2, 5, 3])
    advantages = torch.zeros(4)
    base = _tiny_model().eval()
    with torch.no_grad():
        base.get_output_embeddings().weight.mul_(50.0)  # a sharp policy, as late in training

    def mean_entropy(model):
        with torch.no_grad():
            _, mask, ent = grpo._completion_logprobs(model, generated, attention, prompt_width)
        return ent[mask].mean().item()

    after = {}
    for coef in (0.0, 0.5):
        model = copy.deepcopy(base)
        config = GRPOConfig(model="tiny", kl_coef=0.0, grad_clip=0.0, micro_batch_size=4, entropy_coef=coef)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        grpo._update(model, None, generated, attention, advantages, prompt_width, 0, config, optimizer, torch.device("cpu"), grpo.SINGLE)
        after[coef] = mean_entropy(model)
    assert after[0.0] == pytest.approx(mean_entropy(base))  # no advantage and no bonus: no gradient
    assert after[0.5] > after[0.0] + 1e-3


def test_entropy_target_turns_the_bonus_on_after_a_step_below_it(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    common = dict(model="tiny", group_size=2, prompts_per_step=1, max_new_tokens=4, max_steps=3, eval_every=100,
                  eval_limit=1, kl_coef=0.0, no_save=True, entropy_coef=0.1)

    def coefs(name, **extra):
        run(GRPOConfig(**common, **extra, out_dir=str(tmp_path / name)))
        return [json.loads(line)["entropy_coef"] for line in (tmp_path / name / "train_log.jsonl").read_text().splitlines()]

    assert coefs("always") == [0.1, 0.1, 0.1]  # target 0: every step
    assert coefs("below", entropy_target=1e9) == [0.0, 0.1, 0.1]  # step 1 has no previous entropy
    assert coefs("never", entropy_target=1e-9) == [0.0, 0.0, 0.0]
    run(GRPOConfig(**{**common, "entropy_coef": 0.0}, out_dir=str(tmp_path / "off")))
    assert all("entropy_coef" not in json.loads(line) for line in (tmp_path / "off" / "train_log.jsonl").read_text().splitlines())
    with pytest.raises(ValueError, match="entropy_coef"):
        run(GRPOConfig(**{**common, "entropy_coef": -0.1}, out_dir=str(tmp_path / "bad")))


def test_eval_max_new_tokens_sets_the_eval_limit_and_leaves_training_rollouts_at_max_new_tokens(monkeypatch, tmp_path):
    model, _, _ = _patch_tiny_training(monkeypatch, tmp_path)
    limits = []
    generate = model.generate

    def spy(*args, **kwargs):  # (sampled = a training rollout, limit)
        limits.append((kwargs["do_sample"], kwargs["max_new_tokens"]))
        return generate(*args, **kwargs)

    monkeypatch.setattr(model, "generate", spy)
    common = dict(model="tiny", group_size=2, prompts_per_step=1, max_new_tokens=3, max_steps=1, eval_every=100,
                  eval_limit=1, kl_coef=0.0, no_save=True)
    run(GRPOConfig(**common, out_dir=str(tmp_path / "same")))
    assert set(limits) == {(True, 3), (False, 3)}
    limits.clear()
    run(GRPOConfig(**common, eval_max_new_tokens=5, out_dir=str(tmp_path / "longer")))
    assert set(limits) == {(True, 3), (False, 5)}
    with pytest.raises(ValueError, match="eval_max_new_tokens"):
        run(GRPOConfig(**common, eval_max_new_tokens=5, cache_len=16, out_dir=str(tmp_path / "bad")))


def _ragged_batch(seed: int, lengths: list[int], prompt_width: int = 4):
    torch.manual_seed(seed)
    generated = torch.randint(2, 40, (len(lengths), prompt_width + max(lengths)))
    attention = torch.ones_like(generated)
    for row, length in enumerate(lengths):  # right-padded completions
        attention[row, prompt_width + length :] = 0
    return generated, attention, prompt_width


@pytest.mark.parametrize("offset, cap, scale", [(0.0, 2.0, 1.0), (-5.0, 2.0, 2.0), (1.0, 2.0, math.exp(-1.0))])
def test_truncated_importance_weights_scale_the_policy_gradient(offset, cap, scale):
    """Sampler log-probs = the policy's + offset give every token the ratio exp(-offset), capped at tis_cap."""
    lengths = [7, 2, 5, 3, 7, 1]
    generated, attention, prompt_width = _ragged_batch(2, lengths)
    advantages = torch.tensor([1.0, -1.0, 0.5, -0.5, 0.3, -0.3])
    base = _tiny_model().eval()
    with torch.no_grad():
        token_lp, _, _ = grpo._completion_logprobs(base, generated, attention, prompt_width)
    grads, sums = [], None
    for extra, sampler_lp in (({}, None), ({"tis_cap": cap}, token_lp + offset)):
        model = copy.deepcopy(base)
        config = GRPOConfig(model="tiny", kl_coef=0.0, grad_clip=0.0, micro_batch_size=4, **extra)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        *_, sums, _grad_norm = grpo._update(
            model, None, generated, attention, advantages, prompt_width, 0, config, optimizer, torch.device("cpu"), grpo.SINGLE, None, sampler_lp
        )
        grads.append([p.grad.clone() for p in model.parameters()])
    for plain, weighted in zip(*grads):
        assert torch.allclose(scale * plain, weighted, atol=1e-6)
    stats = grpo._mismatch_stats(sums, grpo.SINGLE, cap)
    assert stats["mismatch_k1"] == pytest.approx(offset, abs=1e-5)
    assert stats["mismatch_k3"] == pytest.approx(math.exp(-offset) - 1 + offset, abs=1e-4)
    assert stats["mismatch_far"] == (1.0 if abs(offset) > math.log(2) else 0.0)
    assert stats["mismatch_seq"] == pytest.approx(abs(offset) * sum(lengths) / len(lengths), abs=1e-4)
    assert stats["mismatch_max"] == pytest.approx(abs(offset), abs=1e-5)
    assert stats["tis_clipped"] == (1.0 if math.exp(-offset) > cap else 0.0)


def test_grpo_step_logs_the_sampler_mismatch_of_the_kept_rows():
    """The sampler's log-probs follow the group selection: only kept rows are compared, position by position."""

    class FirstTokenTokenizer(TinyTokenizer):  # a row is correct when its first completion token is even
        def batch_decode(self, sequences, skip_special_tokens=True):
            return ["<answer>1 + 2</answer>" if int(row[0]) % 2 == 0 else "<answer>1 + 1</answer>" for row in sequences]

    model = _tiny_model().eval()
    lengths, first, shift = [3, 5, 2, 4, 5, 1, 4, 3], [3, 5, 7, 9, 4, 5, 6, 7], 0.3  # groups 0-1 all wrong, 2-3 mixed

    class VLLMRollout:  # grpo._is_vllm checks the class name
        def generate(self, encoded, n, temperature, max_tokens, pad_id, puzzles=None, think_budget=0, return_logprobs=False):
            torch.manual_seed(6)
            ids = encoded["input_ids"].repeat_interleave(n, dim=0)
            completion = torch.full((ids.shape[0], max(lengths)), pad_id, dtype=torch.long)
            valid = torch.zeros_like(completion)
            for row, (length, token) in enumerate(zip(lengths, first)):
                completion[row, :length] = torch.randint(2, 40, (length,))
                completion[row, 0] = token
                valid[row, :length] = 1
            sequences = torch.cat([ids, completion], dim=1)
            attention = torch.cat([encoded["attention_mask"].repeat_interleave(n, dim=0), valid], dim=1)
            with torch.no_grad():
                lp, _, _ = grpo._completion_logprobs(model, sequences, attention, ids.shape[1])
            assert return_logprobs
            return sequences, torch.tensor(lengths), lp - shift

    config = GRPOConfig(model="tiny", group_size=2, prompts_per_step=2, few_shot=0, kl_coef=0.0, log_mismatch=True, rollout_backend="vllm")
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    info = grpo_step(model, None, FirstTokenTokenizer(), [Puzzle((1, 2), 3)] * 4, config, optimizer, torch.device("cpu"), VLLMRollout())
    assert info["kept_groups"] == 2
    assert info["mismatch_k1"] == pytest.approx(-shift, abs=1e-5)
    assert info["mismatch_k3"] == pytest.approx(math.exp(shift) - 1 - shift, abs=1e-5)
    assert info["mismatch_far"] == 0.0 and "tis_clipped" not in info
    assert info["mismatch_seq"] == pytest.approx(shift * sum(lengths[4:]) / 4, abs=1e-5)  # rows 4-7, the kept groups
    assert info["mismatch_max"] == pytest.approx(shift, abs=1e-5)


def test_sampler_logprob_options_need_the_vllm_backend(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    for extra in ({"log_mismatch": True}, {"tis_cap": 2.0}):
        with pytest.raises(ValueError, match="rollout_backend='vllm'"):
            run(GRPOConfig(model="tiny", out_dir=str(tmp_path / "run"), **extra))
    with pytest.raises(ValueError, match="tis_cap"):
        run(GRPOConfig(model="tiny", tis_cap=-1.0, rollout_backend="vllm", out_dir=str(tmp_path / "run")))


def test_vllm_rollout_returns_each_sampled_tokens_logprob(monkeypatch):
    from rlvr_speedrun.vllm_rollout import VLLMRollout as Rollout

    inputs = types.ModuleType("vllm.inputs")
    inputs.TokensPrompt = lambda prompt_token_ids: prompt_token_ids
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)
    monkeypatch.setattr(Rollout, "_params", lambda self, **kwargs: kwargs)

    def flat(values):  # vllm.logprobs.FlatLogprobs with one entry (the sampled token) per position
        return types.SimpleNamespace(start_indices=list(range(len(values))), logprobs=values)

    sample = lambda ids, lps: types.SimpleNamespace(token_ids=ids, logprobs=flat(lps))  # noqa: E731
    outputs = [types.SimpleNamespace(outputs=[sample([5, 6, 7], [-0.1, -0.2, -0.3]), sample([8], [-1.5])])]
    requests = []
    engine = object.__new__(Rollout)
    engine.logprobs = True
    engine.llm = types.SimpleNamespace(generate=lambda prompts, params, use_tqdm: requests.append(params) or outputs)
    encoded = {"input_ids": torch.tensor([[0, 3, 4]]), "attention_mask": torch.tensor([[0, 1, 1]])}
    sequences, finished_at, lp = engine.generate(encoded, 2, 1.0, 4, 0, return_logprobs=True)
    assert requests[0]["logprobs"] is True
    assert sequences.tolist() == [[0, 3, 4, 5, 6, 7], [0, 3, 4, 8, 0, 0]] and finished_at.tolist() == [3, 1]
    assert torch.allclose(lp, torch.tensor([[-0.1, -0.2, -0.3], [-1.5, 0.0, 0.0]]))
    assert len(engine.generate(encoded, 2, 1.0, 4, 0)) == 2 and requests[1]["logprobs"] is False
    engine.logprobs = False
    with pytest.raises(ValueError, match="logprobs=True"):
        engine.generate(encoded, 2, 1.0, 4, 0, return_logprobs=True)


def test_train_ladder_levels_restricts_the_ladder_stream():
    config = GRPOConfig(train_mix="ladder", train_ladder_levels="L2,L6")
    stream, _ = grpo._train_streams(config)
    ops = {next(stream).ops for _ in range(200)}
    assert "+-" not in ops and "+-*" in ops  # L1 is "+-" only; L2 is "+-*"


def test_train_ladder_levels_accepts_the_mini_levels():
    stream, _ = grpo._train_streams(GRPOConfig(train_mix="ladder", train_ladder_levels="L1,M2,M3,M6"))
    puzzles = list(itertools.islice(stream, 200))
    assert {p.level for p in puzzles} == {"L1", "M2", "M3", "M6"}
    assert all(len(p.numbers) == (4 if p.level == "L1" else 3) for p in puzzles)
    default, _ = grpo._train_streams(GRPOConfig(train_mix="ladder"))  # unchanged: the six scored levels only
    assert {p.level for p in itertools.islice(default, 300)} == {"L1", "L2", "L3", "L4", "L5", "L6"}
    with pytest.raises(AssertionError, match="train_ladder_levels"):
        grpo._train_streams(GRPOConfig(train_mix="ladder", train_ladder_levels="L1,M9"))


def _scripted_evals(monkeypatch, scores, seen, pause=0.0):
    """In-loop evals that return `scores` in turn and record the model's weights at each one."""
    turn = iter(scores)

    def evaluate(model, *_args, **_kwargs):
        import time

        time.sleep(pause)
        seen.append({name: tensor.clone() for name, tensor in model.state_dict().items()})
        return {"pass_rate": next(turn)}

    monkeypatch.setattr(grpo, "_evaluate", evaluate)


def _same_weights(model, state) -> bool:
    return all(torch.equal(tensor, state[name]) for name, tensor in model.state_dict().items())


def test_keep_best_dev_ends_on_the_best_evals_weights_with_the_evals_on_the_clock(monkeypatch, tmp_path):
    common = dict(model="tiny", group_size=2, prompts_per_step=1, max_new_tokens=4, max_steps=4, eval_every=1,
                  eval_limit=1, kl_coef=0.0, lr=1e-2, no_save=True)
    # off (the default): the run ends on its last step's weights, and eval time is off the clock
    model, _, _ = _patch_tiny_training(monkeypatch, tmp_path)
    seen = []
    _scripted_evals(monkeypatch, [0.2, 0.5, 0.5, 0.1], seen, pause=0.01)
    result = run(GRPOConfig(**common, out_dir=str(tmp_path / "off")))
    rows = [json.loads(line) for line in (tmp_path / "off" / "eval_log.jsonl").read_text().splitlines()]
    assert not _same_weights(model, seen[2])  # the steps do move the weights
    assert _same_weights(model, seen[3]) and result["final_pass_rate"] == 0.1
    assert "kept_step" not in result and "last_pass_rate" not in result and all("kept_step" not in row for row in rows)
    assert rows[-1]["wall_s"] - rows[-1]["train_s"] >= 0.04
    # on: the weights of the best eval (the later of the two 0.5s), and train_s counts the evals
    model, _, _ = _patch_tiny_training(monkeypatch, tmp_path)
    seen = []
    _scripted_evals(monkeypatch, [0.2, 0.5, 0.5, 0.1], seen, pause=0.01)
    result = run(GRPOConfig(**common, keep_best_dev=True, out_dir=str(tmp_path / "on")))
    rows = [json.loads(line) for line in (tmp_path / "on" / "eval_log.jsonl").read_text().splitlines()]
    assert _same_weights(model, seen[2]) and not _same_weights(model, seen[3])
    assert result["final_pass_rate"] == result["pass_rate"] == 0.5
    assert result["kept_step"] == 3 and result["last_pass_rate"] == 0.1 and result["total_steps"] == 4
    assert [row["kept_step"] for row in rows] == [1, 2, 3, 3]
    assert all(row["train_s"] == row["wall_s"] for row in rows) and rows[-1]["wall_s"] >= 0.04
    # the choice may not be made on the test ladder
    with pytest.raises(ValueError, match="keep_best_dev"):
        run(GRPOConfig(**common, keep_best_dev=True, eval_set="data/ladder_v3_test.jsonl", out_dir=str(tmp_path / "bad")))


def test_rollback_drop_continues_from_the_kept_weights_after_a_drop(monkeypatch, tmp_path):
    common = dict(model="tiny", group_size=2, prompts_per_step=1, max_new_tokens=4, max_steps=4, eval_every=1,
                  eval_limit=1, kl_coef=0.0, lr=1e-2, no_save=True, keep_best_dev=True)
    model, _, _ = _patch_tiny_training(monkeypatch, tmp_path)
    seen = []
    _scripted_evals(monkeypatch, [0.5, 0.45, 0.2, 0.1], seen)
    real_step = grpo.grpo_step
    starts = []

    def recording_step(model, *args, **kwargs):
        starts.append({name: tensor.clone() for name, tensor in model.state_dict().items()})
        return real_step(model, *args, **kwargs)

    monkeypatch.setattr(grpo, "grpo_step", recording_step)
    result = run(GRPOConfig(**common, rollback_drop=0.1, out_dir=str(tmp_path / "run")))
    rows = [json.loads(line) for line in (tmp_path / "run" / "eval_log.jsonl").read_text().splitlines()]
    # 0.45 is within the margin; 0.2 and 0.1 are not, so steps 4 and 5 would start from step 1's weights
    assert [row.get("rolled_back_to") for row in rows] == [None, None, 1, 1]
    assert _same_weights(model, seen[0]) and result["kept_step"] == 1 and result["final_pass_rate"] == 0.5
    assert all(torch.equal(tensor, seen[0][name]) for name, tensor in starts[3].items())
    assert not all(torch.equal(tensor, seen[0][name]) for name, tensor in starts[2].items())
    with pytest.raises(ValueError, match="rollback_drop"):
        run(GRPOConfig(**{**common, "keep_best_dev": False}, rollback_drop=0.1, out_dir=str(tmp_path / "bad")))


def test_keep_best_dev_carries_the_kept_weights_through_a_resume(monkeypatch, tmp_path):
    model, _, _ = _patch_tiny_training(monkeypatch, tmp_path)
    config = GRPOConfig(model="tiny", group_size=2, prompts_per_step=1, max_new_tokens=4, max_steps=4, eval_every=1,
                        eval_limit=1, kl_coef=0.0, lr=1e-2, no_save=True, keep_best_dev=True,
                        resume_dir=str(tmp_path / "resume"), resume_every_s=1e-9, out_dir=str(tmp_path / "run"))
    seen = []
    _scripted_evals(monkeypatch, [0.5, 0.1, 0.2, 0.3], seen)  # the best eval comes before the interruption
    real_step = grpo.grpo_step
    calls = []

    def preempted_step(*args, **kwargs):
        calls.append(True)
        if len(calls) == 3:
            raise KeyboardInterrupt("preempted")
        return real_step(*args, **kwargs)

    monkeypatch.setattr(grpo, "grpo_step", preempted_step)
    with pytest.raises(KeyboardInterrupt):
        run(config)
    monkeypatch.setattr(grpo, "grpo_step", real_step)
    result = run(config)
    rows = [json.loads(line) for line in (tmp_path / "run" / "eval_log.jsonl").read_text().splitlines()]
    assert len(seen) == 4 and [row["kept_step"] for row in rows] == [1, 1, 1, 1]
    assert result["kept_step"] == 1 and result["final_pass_rate"] == 0.5 and result["last_pass_rate"] == 0.3
    assert _same_weights(model, seen[0]) and not _same_weights(model, seen[3])


def test_replay_buffer_keeps_the_newest_entries_per_level_and_spreads_draws_over_levels():
    replay = grpo._Replay(capacity=3, by_level=True, seed=0)
    assert len(replay) == 0 and replay.draw(4) == []
    for i in range(5):
        replay.add(Puzzle((1, 2), 3, level="L1"), np.array([i], dtype=np.int32))
    replay.add(Puzzle((1, 2, 3), 6, level="L4"), np.array([9], dtype=np.int32))
    assert len(replay) == 4
    assert sorted(int(tokens[0]) for _, tokens in replay.pools["L1"]) == [2, 3, 4]  # the two oldest were overwritten
    assert sorted(int(tokens[0]) for _, tokens in replay.draw(400)) == [2, 3, 4, 9]  # no entry twice in one draw
    levels = Counter(puzzle.level for _ in range(400) for puzzle, _ in replay.draw(1))
    assert 150 < levels["L4"] < 250  # half the draws go to the level that holds a single entry
    flat = grpo._Replay(capacity=3, by_level=False, seed=0)
    for i in range(5):
        flat.add(Puzzle((1, 2), 3, level="L1" if i % 2 else "L4"), np.array([i], dtype=np.int32))
    assert list(flat.pools) == [""] and sorted(int(tokens[0]) for _, tokens in flat.draw(9)) == [2, 3, 4]


def test_replay_batch_is_each_stored_puzzles_prompt_followed_by_its_stored_tokens(monkeypatch):
    tokenizer, config, device = TinyTokenizer(), GRPOConfig(model="tiny", sil_rows=64), torch.device("cpu")
    replay = grpo._Replay(8, True)
    assert grpo._replay_batch(replay, tokenizer, config, device) is None  # nothing to replay yet
    stored = {"L1": np.array([5, 6, 7], dtype=np.int32), "L4": np.array([9], dtype=np.int32)}
    replay.add(Puzzle((1, 2), 3, level="L1"), stored["L1"])
    replay.add(Puzzle((4, 5, 6), 15, level="L4"), stored["L4"])
    asked, real = [], grpo._encode_prompts
    monkeypatch.setattr(grpo, "_encode_prompts", lambda tok, puzzles, *args: asked.append(list(puzzles)) or real(tok, puzzles, *args))
    batch = grpo._replay_batch(replay, tokenizer, config, device)
    encoded, prefix_len = real(tokenizer, asked[0], config, device)
    assert sorted(puzzle.level for puzzle in asked[0]) == ["L1", "L4"] and batch.allowed is None
    assert (batch.prompt_width, batch.prefix_len) == (encoded["input_ids"].shape[1], prefix_len)
    assert torch.equal(batch.ids[:, : batch.prompt_width], encoded["input_ids"])
    assert torch.equal(batch.attention[:, : batch.prompt_width], encoded["attention_mask"])
    for row, puzzle in enumerate(asked[0]):
        tokens = stored[puzzle.level].tolist()
        assert batch.attention[row, batch.prompt_width :].tolist() == [1] * len(tokens) + [0] * (3 - len(tokens))
        assert batch.ids[row, batch.prompt_width : batch.prompt_width + len(tokens)].tolist() == tokens


def test_replay_batch_part_timers_leave_the_batch_and_log_each_piece():
    tokenizer, config, device = TinyTokenizer(), GRPOConfig(model="tiny", sil_rows=64), torch.device("cpu")
    batches, parts = [], {"_t": 0.0}
    for timed in (None, parts):
        replay = grpo._Replay(8, True, seed=5)
        replay.add(Puzzle((1, 2), 3, level="L1"), np.array([5, 6, 7], dtype=np.int32))
        replay.add(Puzzle((4, 5, 6), 15, level="L4"), np.array([9], dtype=np.int32))
        batches.append(grpo._replay_batch(replay, tokenizer, config, device, timed))
    assert torch.equal(batches[0].ids, batches[1].ids) and torch.equal(batches[0].attention, batches[1].attention)
    assert (batches[0].prompt_width, batches[0].prefix_len) == (batches[1].prompt_width, batches[1].prefix_len)
    for name in ("rb_draw", "rb_encode", "rb_fill", "rb_allowed"):
        assert parts["t_part_" + name] >= 0.0


def test_replayed_rows_weigh_like_policy_gradient_rows_with_advantage_sil_coef():
    """The imitation term is -sil_coef * (the replayed rows' log-probs) / the batch's token count, added to an unchanged RL term."""
    lengths, replay_lengths = [7, 2, 5, 3], [6, 1, 4]
    generated, attention, prompt_width = _ragged_batch(3, lengths)
    advantages = torch.tensor([1.0, -1.0, 0.5, -0.5])
    replay_ids, replay_attention, replay_width = _ragged_batch(4, replay_lengths, prompt_width=6)
    base = _tiny_model().eval()

    def grads(ids, mask, adv, width, replayed=None, **extra):
        model = copy.deepcopy(base)
        config = GRPOConfig(model="tiny", kl_coef=0.0, grad_clip=0.0, micro_batch_size=2, **extra)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        sums = grpo._update(model, None, ids, mask, adv, width, 0, config, optimizer, torch.device("cpu"), grpo.SINGLE, None, None, replayed)
        return [p.grad.clone() for p in model.parameters()], sums

    plain, plain_sums = grads(generated, attention, advantages, prompt_width)
    replayed = grpo._ReplayBatch(replay_ids, replay_attention, replay_width, 0)
    both, both_sums = grads(generated, attention, advantages, prompt_width, replayed, sil_coef=0.7)
    alone, _ = grads(replay_ids, replay_attention, torch.full((3,), 0.7), replay_width)  # the replayed rows as an RL batch of their own
    scale = sum(replay_lengths) / sum(lengths)  # which divides by its own token count
    for rl, mixed, imitation in zip(plain, both, alone):
        assert torch.allclose(mixed - rl, scale * imitation, atol=1e-6)
    assert any(imitation.abs().max() > 1e-4 for imitation in alone)
    assert all(torch.equal(a, b) for a, b in zip(plain_sums[:4], both_sums[:4]))  # loss, kl, entropy and tokens leave the replay out
    with torch.no_grad():
        token_lp, mask, _ = grpo._completion_logprobs(base, replay_ids, replay_attention, replay_width)
    assert replayed.nll == pytest.approx(-token_lp[mask].mean().item(), abs=1e-5)
    # a step whose own rows are all skipped (no informative group) still replays
    idle, _ = grads(generated, attention, torch.zeros(4), prompt_width, grpo._ReplayBatch(replay_ids, replay_attention, replay_width, 0),
                    sil_coef=0.7, skip_zero_advantage=True)
    for mixed, imitation in zip(idle, alone):
        assert torch.allclose(mixed, scale * imitation, atol=1e-6)


def test_grpo_step_replays_earlier_solutions_and_stores_every_verified_sample(monkeypatch):
    torch.manual_seed(5)
    model, tokenizer, device = _tiny_model(), TinyTokenizer(), torch.device("cpu")
    config = GRPOConfig(group_size=2, prompts_per_step=1, max_new_tokens=4, kl_coef=0.0, sil_rows=64, sil_coef=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    puzzles = [Puzzle((1, 2), 3, level="L1"), Puzzle((1, 2), 3, level="L4")]  # two groups sampled, one kept for the update
    sampled, replayed = [], []
    real_sample, real_update = grpo._sample_batch, grpo._update
    monkeypatch.setattr(grpo, "_sample_batch", lambda *args: sampled.append(real_sample(*args)) or sampled[-1])
    monkeypatch.setattr(grpo, "_update", lambda *args: replayed.append(args[13]) or real_update(*args))
    plain = grpo_step(model, None, tokenizer, puzzles, config, optimizer, device)
    assert not any(key.startswith("sil_") for key in plain) and replayed == [None]  # no buffer, no replay
    replay = grpo._Replay(config.sil_buffer, config.sil_by_level)
    first = grpo_step(model, None, tokenizer, puzzles, config, optimizer, device, None, grpo.SINGLE, replay)
    assert first["kept_groups"] == 1 and replayed[-1] is None  # the buffer was empty when the step drew from it
    assert (first["sil_rows"], first["sil_nll"], first["sil_added"], first["sil_buffer"]) == (0, 0.0, 2, 2)
    generated, attention, _, expanded, _, prompt_width, *_, correct = sampled[-1]
    assert correct.tolist() == [True, False, True, False]  # the tiny tokenizer decodes even rows to the right answer
    for row, key in ((0, "L1"), (2, "L4")):  # the solved row of each group, whichever group the update kept
        ((puzzle, tokens),) = replay.pools[key]
        assert puzzle is puzzles[row // 2] and puzzle is expanded[row]
        assert tokens.tolist() == generated[row, prompt_width:][attention[row, prompt_width:].bool()].tolist()
    second = grpo_step(model, None, tokenizer, puzzles, config, optimizer, device, None, grpo.SINGLE, replay)
    assert (second["sil_rows"], second["sil_added"], second["sil_buffer"]) == (2, 2, 4) and second["sil_nll"] > 0
    assert replayed[-1].ids.shape[0] == 2  # one earlier solution per level, none of this step's own


def test_run_with_self_imitation_fills_an_empty_buffer_in_every_run(monkeypatch, tmp_path):
    """The buffer holds the run's own solutions only: it is not in the resume state, so a resumed run starts it empty."""
    _patch_tiny_training(monkeypatch, tmp_path)
    puzzle = Puzzle((1, 2), 3, level="L1")  # the first sample of each group solves it (TinyTokenizer.batch_decode)
    monkeypatch.setattr(grpo, "_train_streams", lambda config, offset=0: (itertools.repeat(puzzle), [itertools.repeat(puzzle)] * 2))
    common = dict(model="tiny", group_size=2, prompts_per_step=1, max_new_tokens=4, max_steps=4, eval_every=1, eval_limit=1,
                  kl_coef=0.0, no_save=True)

    def train_rows(name):
        return [json.loads(line) for line in (tmp_path / name / "train_log.jsonl").read_text().splitlines()]

    run(GRPOConfig(**common, out_dir=str(tmp_path / "off")))  # off by default: nothing about it in the log
    assert len(train_rows("off")) == 4 and not any(key.startswith("sil_") for row in train_rows("off") for key in row)
    config = GRPOConfig(**common, sil_rows=4, sil_coef=0.5, resume_dir=str(tmp_path / "resume"), resume_every_s=1e-9,
                        out_dir=str(tmp_path / "on"))
    real_step = grpo.grpo_step
    calls = []

    def preempted_step(*args, **kwargs):
        calls.append(True)
        if len(calls) == 3:
            raise KeyboardInterrupt("preempted")
        return real_step(*args, **kwargs)

    monkeypatch.setattr(grpo, "grpo_step", preempted_step)
    with pytest.raises(KeyboardInterrupt):
        run(config)
    state = torch.load(tmp_path / "resume" / "state.pt", weights_only=False)
    assert state["step"] == 2 and not any("sil" in key or "replay" in key for key in state)
    monkeypatch.setattr(grpo, "grpo_step", real_step)
    run(config)
    rows = train_rows("on")
    assert [row["step"] for row in rows] == [1, 2, 3, 4] and [row["sil_added"] for row in rows] == [1, 1, 1, 1]
    assert [row["sil_buffer"] for row in rows] == [1, 2, 1, 2]  # steps 3 and 4 ran after the resume
    assert [row["sil_rows"] for row in rows] == [0, 1, 0, 1]
    assert rows[0]["sil_nll"] == rows[2]["sil_nll"] == 0.0 and rows[1]["sil_nll"] > 0 and rows[3]["sil_nll"] > 0
    with pytest.raises(ValueError, match="self-imitation"):
        run(GRPOConfig(**{**common, "prompts_per_step": 2}, sil_rows=4, out_dir=str(tmp_path / "ranks")), grpo.Dist(0, 2, 0))
    with pytest.raises(ValueError, match="sil_rows"):
        run(GRPOConfig(**common, sil_rows=-1, out_dir=str(tmp_path / "bad")))


def test_hindsight_puzzle_relabels_only_a_well_formed_miss_inside_the_levels_target_range():
    """Unranked screens only (INBOX 2026-11-10 14:54): the relabelled target is the value of the sample's own expression."""
    puzzle = Puzzle((3, 4, 5, 6), 42, solution="3 * 4 + 5 * 6", ops="+-*", level="L2")
    miss = "<answer>3 * 4 + 5 + 6</answer>"  # 23
    relabelled = grpo.hindsight_puzzle(miss, puzzle)
    assert relabelled == Puzzle((3, 4, 5, 6), 23, ops="+-*") and relabelled.level == "L2" and relabelled.solution is None
    assert grpo.verify(miss, relabelled).correct and not grpo.verify(miss, puzzle).correct
    # the level's "needs" rule is not checked on a relabelled pair (L2 needs a "*"): nothing solves or searches it
    assert grpo.hindsight_puzzle("<answer>3 + 4 + 5 + 6</answer>", puzzle).target == 18
    for text in ("<answer>3 * 4 + 5 * 6</answer>",  # solves the puzzle as asked
                 "<answer>3 * 4 +</answer>", "23",  # malformed
                 "<answer>3 * 4 + 5</answer>",  # leaves a number out
                 "<answer>3 * 4 + 5 + 6 + 6</answer>",  # uses one twice
                 "<answer>6 / 3 + 4 * 5</answer>",  # an operator the puzzle doesn't allow
                 "<answer>3 + 4 - 5 - 6</answer>", "<answer>3 * 4 * 5 * 6</answer>"):  # -4 and 360: outside L2's 10-200
        assert grpo.hindsight_puzzle(text, puzzle) is None, text
    assert grpo.hindsight_puzzle("<answer>(3 + 4) / 5 * 6</answer>", Puzzle((3, 4, 5, 6), 42, level="L3")) is None  # 42/5
    wide = Puzzle((3, 4, 5, 6), 420, ops="+-*", level="L5")  # L5's targets are 100-999
    assert grpo.hindsight_puzzle("<answer>3 * 4 * 5 * 6</answer>", wide).target == 360 and grpo.hindsight_puzzle(miss, wide) is None
    taken = frozenset({grpo.puzzle_key(Puzzle((6, 5, 4, 3), 23, ops="+-*"))})  # e.g. a ladder puzzle: never relabelled to
    assert grpo.hindsight_puzzle(miss, puzzle, taken) is None
    assert grpo.hindsight_puzzle(miss, Puzzle((3, 4, 5, 6), 42, ops="+-*")) is None  # no level, so no target range


def test_hindsight_rows_replay_with_their_own_count_and_weight():
    assert grpo._replay_rows(GRPOConfig()) == (0, 1.0)
    assert grpo._replay_rows(GRPOConfig(sil_rows=8, sil_coef=0.5)) == (8, 0.5)
    assert grpo._replay_rows(GRPOConfig(hindsight_rows=16, hindsight_coef=0.25, sil_coef=0.5)) == (16, 0.25)
    generated, attention, prompt_width = _ragged_batch(3, [7, 2, 5, 3])
    replay_ids, replay_attention, replay_width = _ragged_batch(4, [6, 1, 4], prompt_width=6)
    advantages, base = torch.tensor([1.0, -1.0, 0.5, -0.5]), _tiny_model().eval()

    def grads(**extra):
        model = copy.deepcopy(base)
        config = GRPOConfig(model="tiny", kl_coef=0.0, grad_clip=0.0, micro_batch_size=2, **extra)
        replayed = grpo._ReplayBatch(replay_ids, replay_attention, replay_width, 0)
        grpo._update(model, None, generated, attention, advantages, prompt_width, 0, config, torch.optim.SGD(model.parameters(), lr=0.0),
                     torch.device("cpu"), grpo.SINGLE, None, None, replayed)
        return [p.grad.clone() for p in model.parameters()]

    imitation, hindsight = grads(sil_coef=0.7), grads(hindsight_rows=64, hindsight_coef=0.7, sil_coef=0.2)
    assert all(torch.equal(a, b) for a, b in zip(imitation, hindsight))
    assert any(not torch.allclose(a, b, atol=1e-6) for a, b in zip(imitation, grads(sil_coef=0.2)))


def test_grpo_step_with_hindsight_stores_the_relabelled_misses_and_replays_them(monkeypatch):
    torch.manual_seed(5)
    model, tokenizer, device = _tiny_model(), TinyTokenizer(), torch.device("cpu")
    config = GRPOConfig(group_size=2, prompts_per_step=1, max_new_tokens=4, kl_coef=0.0, hindsight_rows=64, hindsight_coef=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    # the tiny tokenizer decodes even rows to "1 + 2" and odd rows to "1 + 1": the first puzzle's even row misses by its value
    puzzles = [Puzzle((1, 2), 30, level="L1"), Puzzle((1, 2), 3, level="L4")]
    monkeypatch.setattr(grpo, "level_by_name", lambda name: types.SimpleNamespace(target_range=(1, 200)))
    sampled, replayed = [], []
    real_sample, real_update = grpo._sample_batch, grpo._update
    monkeypatch.setattr(grpo, "_sample_batch", lambda *args: sampled.append(real_sample(*args)) or sampled[-1])
    monkeypatch.setattr(grpo, "_update", lambda *args: replayed.append(args[13]) or real_update(*args))
    plain = grpo_step(model, None, tokenizer, puzzles, config, optimizer, device)
    assert not any(key.startswith(("hs_", "sil_")) for key in plain) and replayed == [None]  # no buffer, no replay
    replay = grpo._Replay(config.sil_buffer, config.sil_by_level)
    first = grpo_step(model, None, tokenizer, puzzles, config, optimizer, device, None, grpo.SINGLE, replay)
    assert first["kept_groups"] == 1 and replayed[-1] is None  # the buffer was empty when the step drew from it
    assert (first["hs_rows"], first["hs_nll"], first["hs_added"], first["hs_buffer"], first["hs_share"]) == (0, 0.0, 1, 1, 0.25)
    assert not any(key.startswith("sil_") for key in first)
    generated, attention, _, expanded, _, prompt_width, *_, correct = sampled[-1]
    assert correct.tolist() == [False, False, True, False]  # the solved sample is not stored: this is not self-imitation
    assert list(replay.pools) == ["L1"]
    ((puzzle, tokens),) = replay.pools["L1"]
    assert puzzle == Puzzle((1, 2), 3) and puzzle.level == "L1" and expanded[0].target == 30  # the sampled puzzle is left as it was
    assert tokens.tolist() == generated[0, prompt_width:][attention[0, prompt_width:].bool()].tolist()  # tokens as sampled
    second = grpo_step(model, None, tokenizer, puzzles, config, optimizer, device, None, grpo.SINGLE, replay)
    assert (second["hs_rows"], second["hs_added"], second["hs_buffer"]) == (1, 1, 2) and second["hs_nll"] > 0
    assert replayed[-1].ids.shape[0] == 1  # the earlier relabelled pair, none of this step's own
    # the real L1 range is 10-200, so the same miss (value 3) is not usable; nor is a pair whose key is excluded
    excluded = grpo._Replay(config.sil_buffer, config.sil_by_level, 0, frozenset({grpo.puzzle_key(Puzzle((1, 2), 3))}))
    third = grpo_step(model, None, tokenizer, puzzles, config, optimizer, device, None, grpo.SINGLE, excluded)
    assert (third["hs_added"], third["hs_buffer"], third["hs_share"]) == (0, 0, 0.0)
    monkeypatch.undo()
    out_of_range = grpo._Replay(config.sil_buffer, config.sil_by_level)
    fourth = grpo_step(model, None, tokenizer, puzzles, config, optimizer, device, None, grpo.SINGLE, out_of_range)
    assert (fourth["hs_added"], fourth["hs_buffer"], fourth["hs_share"]) == (0, 0, 0.0)


def test_run_with_hindsight_relabelling_is_off_by_default_and_needs_the_ladder_mix(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    puzzle = Puzzle((1, 2), 30, level="L1")  # the first sample of each group ("1 + 2") misses it by its value
    monkeypatch.setattr(grpo, "_train_streams", lambda config, offset=0: (itertools.repeat(puzzle), [itertools.repeat(puzzle)] * 2))
    monkeypatch.setattr(grpo, "level_by_name", lambda name: types.SimpleNamespace(target_range=(1, 200)))
    common = dict(model="tiny", group_size=2, prompts_per_step=1, max_new_tokens=4, max_steps=4, eval_every=1, eval_limit=1,
                  kl_coef=0.0, no_save=True, train_mix="ladder")

    def train_rows(name):
        return [json.loads(line) for line in (tmp_path / name / "train_log.jsonl").read_text().splitlines()]

    run(GRPOConfig(**common, out_dir=str(tmp_path / "off")))  # off by default: nothing about it in the log
    assert len(train_rows("off")) == 4 and not any(key.startswith("hs_") for row in train_rows("off") for key in row)
    run(GRPOConfig(**common, hindsight_rows=64, hindsight_coef=0.5, out_dir=str(tmp_path / "on")))
    rows = train_rows("on")
    assert [row["hs_added"] for row in rows] == [1, 1, 1, 1] and [row["hs_buffer"] for row in rows] == [1, 2, 3, 4]
    assert [row["hs_rows"] for row in rows] == [0, 1, 2, 3] and [row["hs_share"] for row in rows] == [0.5] * 4
    assert rows[0]["hs_nll"] == 0.0 and all(row["hs_nll"] > 0 for row in rows[1:])
    assert not any(key.startswith("sil_") for row in rows for key in row)
    # the buffer never takes a pair whose relabelled puzzle is in a ladder set
    monkeypatch.setattr(grpo, "ladder_keys", lambda: frozenset({grpo.puzzle_key(Puzzle((1, 2), 3))}))
    run(GRPOConfig(**common, hindsight_rows=64, out_dir=str(tmp_path / "ladder")))
    assert [(row["hs_added"], row["hs_buffer"], row["hs_rows"]) for row in train_rows("ladder")] == [(0, 0, 0)] * 4
    for name, bad, dist in (("sil", dict(hindsight_rows=4, sil_rows=4), grpo.SINGLE),
                            ("mix", dict(hindsight_rows=4, train_mix=""), grpo.SINGLE),
                            ("ranks", dict(hindsight_rows=4, prompts_per_step=2), grpo.Dist(0, 2, 0)),
                            ("rows", dict(hindsight_rows=-1), grpo.SINGLE),
                            ("coef", dict(hindsight_rows=4, hindsight_coef=-0.5), grpo.SINGLE)):
        with pytest.raises(ValueError, match="hindsight"):
            run(GRPOConfig(**{**common, **bad}, out_dir=str(tmp_path / name)), dist)


def test_lm_windows_add_lm_coef_times_their_mean_cross_entropy():
    """The pretraining term is lm_coef * the windows' mean next-token cross-entropy, added to an unchanged RL term."""
    generated, attention, prompt_width = _ragged_batch(3, [7, 2, 5, 3])
    advantages = torch.tensor([1.0, -1.0, 0.5, -0.5])
    windows = torch.randint(2, 40, (3, 9), generator=torch.Generator().manual_seed(5))
    base = _tiny_model().eval()

    def grads(lm=None, **extra):
        model = copy.deepcopy(base)
        config = GRPOConfig(model="tiny", kl_coef=0.0, grad_clip=0.0, micro_batch_size=2, **extra)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        sums = grpo._update(model, None, generated, attention, advantages, prompt_width, 0, config, optimizer, torch.device("cpu"),
                            grpo.SINGLE, None, None, None, lm)
        return [p.grad.clone() for p in model.parameters()], sums

    plain, plain_sums = grads()
    lm = grpo._LMBatch(windows)
    both, both_sums = grads(lm, lm_coef=0.3)
    model = copy.deepcopy(base)
    ce = torch.nn.functional.cross_entropy(model(input_ids=windows[:, :-1]).logits.reshape(-1, 40), windows[:, 1:].reshape(-1))
    ce.backward()
    for rl, mixed, p in zip(plain, both, model.parameters()):
        assert torch.allclose(mixed - rl, 0.3 * p.grad, atol=1e-6)
    assert all(torch.equal(a, b) for a, b in zip(plain_sums[:4], both_sums[:4]))  # loss, kl, entropy and tokens leave it out
    assert lm.loss == pytest.approx(ce.item(), abs=1e-5)


def test_lm_batch_draws_the_same_windows_for_a_seed_and_step_and_checks_the_vocabulary():
    data = np.arange(1000, dtype=np.uint16)
    config = GRPOConfig(model="tiny", lm_rows=4, lm_seq_len=8, seed=3)
    first = grpo._lm_batch(data, config, 7, 1000, torch.device("cpu")).ids
    assert first.shape == (4, 9) and torch.equal(first, grpo._lm_batch(data, config, 7, 1000, torch.device("cpu")).ids)
    assert not torch.equal(first, grpo._lm_batch(data, config, 8, 1000, torch.device("cpu")).ids)
    assert all(torch.equal(row, torch.arange(int(row[0]), int(row[0]) + 9)) for row in first)  # contiguous windows of the file
    with pytest.raises(ValueError, match="vocabulary"):
        grpo._lm_batch(data, config, 7, 5, torch.device("cpu"))


def test_run_with_lm_rows_logs_the_lm_loss_and_is_off_by_default(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    tokens = tmp_path / "tokens.bin"
    (np.arange(500, dtype=np.uint16) % 37 + 2).astype(np.uint16).tofile(tokens)
    common = dict(model="tiny", group_size=2, prompts_per_step=1, max_new_tokens=4, max_steps=3, eval_every=1, eval_limit=1,
                  kl_coef=0.0, no_save=True)

    def train_rows(name):
        return [json.loads(line) for line in (tmp_path / name / "train_log.jsonl").read_text().splitlines()]

    run(GRPOConfig(**common, out_dir=str(tmp_path / "off")))
    assert len(train_rows("off")) == 3 and not any("lm_loss" in row for row in train_rows("off"))
    run(GRPOConfig(**common, lm_rows=2, lm_seq_len=16, lm_tokens=str(tokens), out_dir=str(tmp_path / "on")))
    assert len(train_rows("on")) == 3 and all(row["lm_loss"] > 0 for row in train_rows("on"))
    for name, bad, dist in (("missing", dict(lm_rows=2, lm_tokens=str(tmp_path / "none.bin")), grpo.SINGLE),
                            ("ranks", dict(lm_rows=2, lm_tokens=str(tokens), prompts_per_step=2), grpo.Dist(0, 2, 0)),
                            ("rows", dict(lm_rows=-1), grpo.SINGLE),
                            ("coef", dict(lm_rows=2, lm_tokens=str(tokens), lm_coef=-1.0), grpo.SINGLE),
                            ("seq", dict(lm_rows=2, lm_tokens=str(tokens), lm_seq_len=0), grpo.SINGLE)):
        with pytest.raises(ValueError, match="lm_rows"):
            run(GRPOConfig(**{**common, **bad}, out_dir=str(tmp_path / name)), dist)



def test_vllm_engine_args_are_checked_and_passed_to_the_engine(tmp_path, monkeypatch):
    import sys
    import types

    for bad in (dict(vllm_engine_args='{"async_scheduling": true}'),  # the hf backend has no engine
                dict(vllm_engine_args="[1]", rollout_backend="vllm")):
        with pytest.raises(ValueError, match="vllm_engine_args"):
            run(GRPOConfig(model="unused", out_dir=str(tmp_path / "bad"), **bad))
    seen = {}

    class LLM:
        def __init__(self, *args, **kwargs):
            seen.update(kwargs)

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=LLM))
    from rlvr_speedrun.vllm_rollout import VLLMRollout as Rollout

    Rollout("m", 64, 0.3, 0)
    assert "async_scheduling" not in seen  # off by default
    Rollout("m", 64, 0.3, 0, engine_args={"async_scheduling": True})
    assert seen["async_scheduling"] is True and seen["enable_prefix_caching"] is True


def test_pg_skip_zeroes_the_policy_gradient_of_the_masked_tokens_only():
    """Masking every token of row 0 (and one of row 2) gives the gradient of the same advantages with those set to 0."""
    lengths = [7, 2, 5, 3, 7, 1]
    generated, attention, prompt_width = _ragged_batch(2, lengths)
    advantages = torch.tensor([1.0, -1.0, 0.5, -0.5, 0.3, -0.3])
    base = _tiny_model().eval()
    skip = torch.zeros(len(lengths), generated.shape[1] - prompt_width, dtype=torch.bool)
    skip[0] = True
    skip[2, 1] = True
    grads = []
    for adv, pg_skip in ((advantages, skip), (advantages * torch.tensor([0.0, 1, 1, 1, 1, 1]), None)):
        model = copy.deepcopy(base)
        config = GRPOConfig(model="tiny", kl_coef=0.0, grad_clip=0.0, micro_batch_size=4, mask_answer_open=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        grpo._update(
            model, None, generated, attention, adv, prompt_width, 0, config, optimizer, torch.device("cpu"), grpo.SINGLE, None, None,
            None, None, pg_skip,
        )
        grads.append([p.grad.clone() for p in model.parameters()])
    assert not all(torch.allclose(a, b, atol=1e-7) for a, b in zip(*grads))  # row 2's masked token still differs
    skip[2, 1] = False
    model = copy.deepcopy(base)
    grpo._update(
        model, None, generated, attention, advantages, prompt_width, 0, config, torch.optim.SGD(model.parameters(), lr=0.0),
        torch.device("cpu"), grpo.SINGLE, None, None, None, None, skip,
    )
    for plain, masked in zip(grads[1], [p.grad for p in model.parameters()]):
        assert torch.allclose(plain, masked, atol=1e-6)


def test_prefetch_puzzle_draw_matches_inline_draw():
    """prefetch_puzzle_draw: the thread's puzzles and the mix rng states after each step equal the inline draw's,
    with the curriculum's easy streams in play and from a resumed rng state."""
    import random as _random

    _DrawAhead, _draw_puzzles, _train_streams = grpo._DrawAhead, grpo._draw_puzzles, grpo._train_streams
    for mix in ("", "ladder"):
        config = GRPOConfig(train_mix=mix, curriculum_steps=6, prompts_per_step=5, oversample=2, max_steps=9,
                            fast_puzzle_draw=mix == "ladder")
        rng = _random.Random(config.seed)
        rng.random()  # a mid-run state, as after a resume
        stream, easy = _train_streams(config)
        inline = []
        for step in range(3, 10):
            inline.append((_draw_puzzles(config, step, rng, stream, easy), rng.getstate()))
        rng = _random.Random(config.seed)
        rng.random()
        stream, easy = _train_streams(config)
        ahead = _DrawAhead(config, rng, stream, easy, 3)
        try:
            got = [ahead.get(step)[:2] for step in range(3, 10)]
        finally:
            ahead.close()
        assert got == inline
        assert any(p != q for p, q in zip(got[0][0], got[-1][0]))


def test_prefetch_encode_matches_inline_encode():
    """prefetch_encode: the draw thread's encoded prompts (on its tokenizer copy, on the CPU) equal `_encode_prompts`
    on the step's shard of the same puzzles, for one rank and for rank 1 of 2."""
    import random as _random

    class Rank1Of2:
        def shard(self, items):
            return items[1::2]

    tokenizer = TinyTokenizer()
    for dist in (grpo.SINGLE, Rank1Of2()):
        config = GRPOConfig(train_mix="ladder", prompts_per_step=6, max_steps=5, fast_puzzle_draw=True,
                            prefetch_puzzle_draw=True, prefetch_encode=True, pad_to_multiple=8)
        stream, easy = grpo._train_streams(config)
        ahead = grpo._DrawAhead(config, _random.Random(config.seed), stream, easy, 1, copy.deepcopy(tokenizer), dist)
        try:
            got = [ahead.get(step) for step in range(1, 6)]
        finally:
            ahead.close()
        for puzzles, _, (encoded, prefix_len) in got:
            want, want_prefix = grpo._encode_prompts(tokenizer, dist.shard(puzzles), config, torch.device("cpu"))
            assert prefix_len == want_prefix
            assert encoded.keys() == want.keys()
            assert all(torch.equal(encoded[k], want[k]) for k in want)
        assert got[0][2][0]["input_ids"].shape[0] == len(dist.shard(got[0][0]))


def test_run_prefetch_encode_gives_the_same_steps(monkeypatch, tmp_path):
    """run with prefetch_encode: the same puzzles and the same logged losses as without it, and each step gets the
    encoding the step would have made itself."""
    _, tokenizer, _ = _patch_tiny_training(monkeypatch, tmp_path)
    real_step = grpo.grpo_step

    def logged(encode):
        name = "on" if encode else "off"
        config = GRPOConfig(model="tiny", group_size=2, prompts_per_step=3, max_new_tokens=4, max_steps=4, eval_every=100,
                            eval_limit=1, kl_coef=0.0, no_save=True, curriculum_steps=50, prefetch_puzzle_draw=True,
                            prefetch_encode=encode, out_dir=str(tmp_path / name))
        seen = []

        def step(*args, **kwargs):
            ahead = args[11]
            assert (ahead is not None) == encode
            if ahead is not None:
                want, prefix_len = grpo._encode_prompts(tokenizer, args[3], args[4], torch.device("cpu"))
                assert ahead[1] == prefix_len and all(torch.equal(ahead[0][k], want[k]) for k in want)
            seen.append(list(args[3]))
            return real_step(*args, **kwargs)

        monkeypatch.setattr(grpo, "grpo_step", step)
        torch.manual_seed(0)
        run(config)
        rows = [json.loads(line) for line in open(tmp_path / name / "train_log.jsonl")]
        return seen, [r.get("loss") for r in rows]

    (off_seen, off_loss), (on_seen, on_loss) = logged(False), logged(True)
    assert len(off_seen) == 4 and on_seen == off_seen
    assert on_loss == off_loss


def test_run_prefetch_replay_gives_the_same_steps(monkeypatch, tmp_path):
    """run with sil_rows and prefetch_replay: the same logged losses and replay stats as without it, and the update
    gets the thread's batch on the step's device."""
    model, _, _ = _patch_tiny_training(monkeypatch, tmp_path)
    start = copy.deepcopy(model.state_dict())  # both runs train the one patched model from the same weights
    puzzles = [Puzzle((1, 2), 3, level="L1"), Puzzle((1, 2), 3, level="L4")]  # the first sample of each group solves it
    monkeypatch.setattr(grpo, "_train_streams", lambda config, offset=0: (itertools.cycle(puzzles), [itertools.cycle(puzzles)] * 2))

    def logged(ahead):
        name = "on" if ahead else "off"
        config = GRPOConfig(model="tiny", group_size=2, prompts_per_step=2, max_new_tokens=4, max_steps=5, eval_every=100,
                            eval_limit=1, kl_coef=0.0, no_save=True, sil_rows=3, sil_coef=0.5, sil_buffer=3,
                            prefetch_replay=ahead, out_dir=str(tmp_path / name))
        model.load_state_dict(start)
        model.train()  # as a fresh model is (a run leaves it in eval mode)
        torch.manual_seed(0)
        run(config)
        rows = [json.loads(line) for line in open(tmp_path / name / "train_log.jsonl")]
        return [{k: r.get(k) for k in ("loss", "sil_rows", "sil_nll", "sil_added", "sil_buffer")} for r in rows]

    off = logged(False)
    threads = []
    real = grpo._Replay.ahead
    monkeypatch.setattr(grpo._Replay, "ahead", lambda self, *args: threads.append(1) or real(self, *args))
    on = logged(True)
    assert len(off) == 5 and sum(r["sil_rows"] for r in off) >= 8 and off[-1]["sil_buffer"] == 6  # both pools full
    assert on == off and len(threads) == 5


def test_run_prefetch_puzzle_draw_gives_the_same_steps_and_resumes(monkeypatch, tmp_path):
    """run with prefetch_puzzle_draw: every step's puzzles equal those without it, through an interruption and a
    resume from the saved state (whose mix rng must not include the thread's draw ahead)."""
    _patch_tiny_training(monkeypatch, tmp_path)
    real_step = grpo.grpo_step

    def puzzles_by_step(prefetch):
        name = "on" if prefetch else "off"
        config = GRPOConfig(model="tiny", group_size=2, prompts_per_step=3, max_new_tokens=4, max_steps=5, eval_every=100,
                            eval_limit=1, kl_coef=0.0, no_save=True, curriculum_steps=50, prefetch_puzzle_draw=prefetch,
                            resume_dir=str(tmp_path / f"resume_{name}"), resume_every_s=1e-9, out_dir=str(tmp_path / name))
        seen = []

        def step(*args, **kwargs):
            seen.append(list(args[3]))
            if len(seen) == 3:
                raise KeyboardInterrupt("preempted")
            return real_step(*args, **kwargs)

        monkeypatch.setattr(grpo, "grpo_step", step)
        with pytest.raises(KeyboardInterrupt):
            run(config)
        monkeypatch.setattr(grpo, "grpo_step", lambda *a, **k: seen.append(list(a[3])) or real_step(*a, **k))
        assert run(config)["total_steps"] == 5
        return seen

    off, on = puzzles_by_step(False), puzzles_by_step(True)
    assert len(off) == 6  # steps 1-3 (3 interrupted), then 3-5 after the resume
    assert on == off


def test_layer_group_names():
    assert grpo._layer_group("model.layers.12.self_attn.q_proj.weight") == "L12"
    assert grpo._layer_group("model.embed_tokens.weight") == "embed"
    assert grpo._layer_group("lm_head.weight") == "lm_head"
    assert grpo._layer_group("model.norm.weight") == "norm"
    assert grpo._layer_group("transformer.h.0.attn.c_attn.weight") == "L0"


def test_layer_grad_norms_add_up_to_the_global_norm():
    torch.manual_seed(3)
    model = _tiny_model()
    tokenizer = TinyTokenizer()
    config = GRPOConfig(group_size=4, prompts_per_step=2, max_new_tokens=4, kl_coef=0.0, grad_clip=1e9)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    puzzles = [Puzzle((1, 2), 3), Puzzle((10, 20, 30), 60)]
    for _ in range(4):  # until some group has reward variance (a step with none has no gradient)
        result = grpo_step(model, None, tokenizer, puzzles, config, optimizer, torch.device("cpu"), layer_grads=True)
        if result["grad_norm"] > 0:
            break
    norms = result["layer_grad_norm"]
    assert "L0" in norms
    assert math.isclose(math.sqrt(sum(v * v for v in norms.values())), result["grad_norm"], rel_tol=1e-4)
    plain = grpo_step(model, None, tokenizer, puzzles, config, optimizer, torch.device("cpu"))
    assert "layer_grad_norm" not in plain


def test_run_writes_capped_samples_layer_norms_and_eval_answers(monkeypatch, tmp_path):
    _patch_tiny_training(monkeypatch, tmp_path)
    out = tmp_path / "logging"
    config = GRPOConfig(
        model="tiny",
        group_size=2,
        prompts_per_step=2,
        max_new_tokens=4,
        max_steps=2,
        eval_every=1,
        eval_limit=1,
        kl_coef=0.0,
        no_save=True,
        sample_every=1,
        sample_limit=3,
        layer_grad_every=2,
        eval_answers=True,
        out_dir=str(out),
    )
    run(config)
    samples = [json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()]
    assert [row["step"] for row in samples] == [1, 1, 1, 2, 2, 2]
    train = [json.loads(line) for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert ["layer_grad_norm" in row for row in train] == [False, True]
    for row in train:  # always-on curves (INBOX 12-05): truncation apart from the other malformed causes, lengths
        assert 0.0 <= row["truncated_rate"] <= 1.0 and 0.0 <= row["malformed_other_rate"] <= row["malformed_rate"] + 1e-9
        assert 1.0 <= row["len_mean"] <= row["len_p90"] + 1e-9 <= 4.0 + 1e-9
    evals = [json.loads(line) for line in (out / "eval_log.jsonl").read_text().splitlines()]
    assert all(0.0 <= row["truncated_rate"] <= 1.0 and 0 < row["len_mean"] <= 4 for row in evals)
    answers = [json.loads(line) for line in (out / "eval_answers.jsonl").read_text().splitlines()]
    assert [row["step"] for row in answers] == [1, 2]
    assert set(answers[0]) == {"step", "puzzle", "completions", "rewards"}
    assert all("answers" not in json.loads(line) for line in (out / "eval_log.jsonl").read_text().splitlines())


def test_diag_weights_counts_updates_that_bf16_rounding_hides():
    model = torch.nn.Module()
    model.small = torch.nn.Parameter(torch.ones(4))  # group "small": steps of 1e-5 are below bf16's resolution at 1.0
    model.big = torch.nn.Parameter(torch.ones(4))
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    model.small.grad = torch.tensor([1e-5, 1e-5, 0.0, 0.0])
    model.big.grad = torch.full((4,), 0.25)
    snapshot = grpo._diag_snapshot(model)
    optimizer.step()
    out = grpo._diag_weights(snapshot, optimizer)
    assert out["diag_unchanged"] == {"small": 0.5, "big": 0.0}
    assert out["diag_bf16_lost"] == {"small": 1.0, "big": 0.0}
    assert out["diag_update_ratio"]["big"] == pytest.approx(0.25)
    assert "diag_opt_norm" not in out  # plain SGD keeps no state


def test_ema_clip_drops_exactly_the_tokens_past_the_clip_in_the_advantage_direction():
    """ema_clip_eps: the gradient equals pg_skip's with the tokens where pi / pi_ema is past 1 +/- eps (in the advantage's
    direction) masked; an EMA equal to the weights clips nothing; the EMA then moves by (1 - decay) toward the weights."""
    lengths = [7, 2, 5, 3, 7, 1]
    generated, attention, prompt_width = _ragged_batch(3, lengths)
    advantages = torch.tensor([1.0, -1.0, 0.5, -0.5, 0.3, -0.3])
    base = _tiny_model().eval()
    config = GRPOConfig(model="tiny", kl_coef=0.0, grad_clip=0.0, micro_batch_size=4, ema_clip_eps=0.2, ema_decay=0.9)
    device = torch.device("cpu")

    def grads(ema=None, pg_skip=None, lr=0.0):
        model = copy.deepcopy(base)
        if ema == "fresh":
            ema = grpo._Ema(model, copy.deepcopy(base), config.ema_decay, device)
        elif ema is not None:
            ema = grpo._Ema(model, copy.deepcopy(ema), config.ema_decay, device)
            ema.model.load_state_dict(perturbed.state_dict())
        grpo._update(
            model, None, generated, attention, advantages, prompt_width, 0, config, torch.optim.SGD(model.parameters(), lr=lr), device,
            grpo.SINGLE, None, None, None, None, pg_skip, ema=ema,
        )
        return [p.grad.clone() for p in model.parameters()], ema, model

    plain, _, _ = grads()
    same, ema, _ = grads("fresh")
    assert ema.stats(grpo.SINGLE)["ema_clip_frac"] == 0.0
    for a, b in zip(plain, same):
        assert torch.allclose(a, b, atol=1e-6)

    torch.manual_seed(5)
    perturbed = copy.deepcopy(base)
    with torch.no_grad():
        for p in perturbed.parameters():
            p.add_(0.3 * torch.randn_like(p))
    with torch.no_grad():
        lp, completion_mask, _ = grpo._completion_logprobs(base, generated, attention, prompt_width, config.temperature)
        ema_lp, _, _ = grpo._completion_logprobs(perturbed, generated, attention, prompt_width, config.temperature)
    log_r = lp - ema_lp
    adv = advantages.unsqueeze(1).expand_as(log_r)
    outside = ((adv > 0) & (log_r > math.log(1.2))) | ((adv < 0) & (log_r < math.log(0.8)))
    outside &= completion_mask.bool()
    assert 0 < outside.sum() < completion_mask.sum()  # the test checks both sides
    clipped, ema, _ = grads(perturbed)
    stats = ema.stats(grpo.SINGLE)
    assert stats["ema_clip_frac"] == pytest.approx(outside.sum().item() / completion_mask.sum().item())
    assert stats["ema_logr_abs"] == pytest.approx(log_r[completion_mask.bool()].abs().mean().item(), rel=1e-4)
    masked, _, _ = grads(pg_skip=outside)
    assert not all(torch.allclose(a, b, atol=1e-7) for a, b in zip(plain, clipped))
    for a, b in zip(masked, clipped):
        assert torch.allclose(a, b, atol=1e-6)

    _, ema, model = grads("fresh", lr=0.5)  # the step moves the weights; the EMA follows by 1 - decay
    for e, b, m in zip(ema.model.parameters(), base.parameters(), model.parameters()):
        assert torch.allclose(e, 0.9 * b + 0.1 * m, atol=1e-6)


def test_ema_clip_eps_is_checked():
    with pytest.raises(ValueError, match="ema_clip_eps"):
        run(GRPOConfig(model="tiny", ema_clip_eps=1.5, max_steps=1))
