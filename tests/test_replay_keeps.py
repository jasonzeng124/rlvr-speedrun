import copy

import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from rlvr_speedrun import grpo

_REAL = (grpo._sample_batch, grpo._Replay.draw_kept, grpo._allowed_tokens, grpo._kept_prompts)  # before any run patches them


@pytest.fixture(scope="module")
def tokenizer():
    tokenizer = copy.deepcopy(AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M"))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token  # as load_tokenizer does
    return tokenizer


def _llama(tokenizer):
    torch.manual_seed(2)
    config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=128, rope_theta=10000.0, pad_token_id=tokenizer.pad_token_id,
                         eos_token_id=tokenizer.eos_token_id, tie_word_embeddings=True)
    return LlamaForCausalLM(config).eval()


def _train(monkeypatch, tmp_path, tokenizer, keep):
    """Three native-backend steps with self-imitation, every sample counted as solved so the buffer fills; returns
    the trained weights, the train log, and what each replay draw handed over (per entry: allowed sets, prompt suffix)."""
    model = _llama(tokenizer)
    monkeypatch.setattr(grpo, "load_tokenizer", lambda _name: tokenizer)
    monkeypatch.setattr(grpo, "load_causal_model", lambda _name, _device, _dtype: (model, torch.device("cpu")))
    real_sample, real_draw, real_allowed, real_kept_prompts = _REAL
    monkeypatch.setattr(grpo, "_sample_batch", lambda *args: (lambda out: out[:-1] + (torch.ones_like(out[-1]),))(real_sample(*args)))
    handed = []
    monkeypatch.setattr(grpo._Replay, "draw_kept", lambda self, n: (lambda out: handed.append(out[1]) or out)(real_draw(self, n)))

    def kept_prompts(tokenizer, puzzles, suffix_ids, config, device):  # the kept ids laid out = the prompts tokenized again
        out = real_kept_prompts(tokenizer, puzzles, suffix_ids, config, device)
        again = grpo._encode_prompts(tokenizer, puzzles, config, device)
        assert out[1] == again[1] > 0 and all(torch.equal(out[0][k], again[0][k]) for k in ("input_ids", "attention_mask"))
        return out

    monkeypatch.setattr(grpo, "_kept_prompts", kept_prompts)

    def checked(tokenizer, generated, attention, prompt_width, puzzles, think_budget=0, sampled=None):
        out = real_allowed(tokenizer, generated, attention, prompt_width, puzzles, think_budget, sampled)
        assert out == real_allowed(tokenizer, generated, attention, prompt_width, puzzles, think_budget)  # stored sets = recomputed
        return out

    monkeypatch.setattr(grpo, "_allowed_tokens", checked)
    config = grpo.GRPOConfig(model="tiny", rollout_backend="native", constrain_answer=True, think_budget=4, group_size=2, prompts_per_step=2,
                             max_new_tokens=12, eval_max_new_tokens=12, max_steps=3, eval_every=3, eval_limit=2, kl_coef=0.0, no_save=True,
                             out_dir=str(tmp_path / f"keep{int(keep)}"), reuse_sampler_allowed=True, sil_rows=4, sil_coef=0.5,
                             replay_keeps_allowed=keep, replay_keeps_prompt=keep, seed=1)
    grpo.run(config)
    log = (tmp_path / f"keep{int(keep)}" / "train_log.jsonl").read_text()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}, log, handed


def test_replay_keeps_allowed_trains_the_same(monkeypatch, tmp_path, tokenizer):
    import json

    off, off_log, off_handed = _train(monkeypatch, tmp_path, tokenizer, False)
    on, on_log, on_handed = _train(monkeypatch, tmp_path, tokenizer, True)
    assert off_handed == [] and sum(a is not None for draw in on_handed for a, _ in draw) > 0  # stored sets were used
    assert all(suffix is not None for draw in on_handed for _, suffix in draw) and any(on_handed)  # and every prompt kept
    assert off.keys() == on.keys() and all(torch.equal(off[k], on[k]) for k in off)
    same = ("loss", "kl", "mean_reward", "sil_rows", "sil_nll", "sil_added", "sil_buffer", "entropy")
    for a, b in zip(off_log.splitlines(), on_log.splitlines(), strict=True):
        a, b = json.loads(a), json.loads(b)
        assert {k: a.get(k) for k in same} == {k: b.get(k) for k in same}
    assert json.loads(on_log.splitlines()[-1]).get("sil_rows", 0) > 0


def test_replay_keeps_allowed_is_off_by_default_and_needs_reuse(tmp_path):
    assert grpo.GRPOConfig().replay_keeps_allowed is False and grpo.GRPOConfig().replay_keeps_prompt is False
    with pytest.raises(ValueError, match="replay_keeps_allowed needs reuse_sampler_allowed"):
        grpo.run(grpo.GRPOConfig(model="tiny", replay_keeps_allowed=True, no_save=True, out_dir=str(tmp_path / "bad")))
