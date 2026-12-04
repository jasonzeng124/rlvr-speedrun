import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from rlvr_speedrun.constrained import CLOSE, OPEN
from rlvr_speedrun.countdown import Puzzle
from rlvr_speedrun.fast_rollout import NativeRollout


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")


def _llama(tokenizer, kv_heads=2, seed=0):
    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=kv_heads, max_position_embeddings=128, rope_theta=10000.0,
                         pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
                         tie_word_embeddings=True)
    return LlamaForCausalLM(config).eval()


def _left_padded(rows, pad):
    width = max(len(r) for r in rows)
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, width - len(r) :] = torch.tensor(r)
        mask[i, width - len(r) :] = 1
    return {"input_ids": ids, "attention_mask": mask}


@pytest.mark.parametrize("kv_heads", [4, 2])
def test_greedy_tokens_are_the_hf_models_argmax(tokenizer, kv_heads):
    model = _llama(tokenizer, kv_heads)
    pad = tokenizer.pad_token_id or tokenizer.eos_token_id
    rows = [tokenizer.encode(t, add_special_tokens=False) for t in ["Use 3 and 7 to make 10.", "Hi", "a b c d e f g h i j k"]]
    encoded = _left_padded(rows, pad)
    engine = NativeRollout(model, tokenizer, 64, seed=0, dtype=torch.float32, cuda_graphs=False, batch_bucket=4, key_bucket=8)
    sequences, finished = engine.generate(encoded, 2, 0.0, 12, pad)
    width = encoded["input_ids"].shape[1]
    assert sequences.shape[0] == 6
    for r in range(6):
        prompt = rows[r // 2]
        completion = sequences[r, width : width + finished[r]].tolist()
        full = torch.tensor([prompt + completion])
        with torch.no_grad():
            logits = model(full).logits[0]
        expected = logits[len(prompt) - 1 : len(prompt) - 1 + len(completion)].argmax(-1).tolist()
        assert completion == expected
        assert sequences[r, width + finished[r] :].eq(pad).all()

    # after an update, sync() copies the new weights in
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    engine.sync(model)
    sequences, finished = engine.generate(encoded, 1, 0.0, 6, pad)
    completion = sequences[0, width : width + finished[0]].tolist()
    with torch.no_grad():
        logits = model(torch.tensor([rows[0] + completion])).logits[0]
    assert completion == logits[len(rows[0]) - 1 : len(rows[0]) - 1 + len(completion)].argmax(-1).tolist()


def test_constrained_samples_follow_the_grammar_and_stop_at_close(tokenizer):
    model = _llama(tokenizer, seed=1)
    pad = tokenizer.pad_token_id or tokenizer.eos_token_id
    puzzles = [Puzzle((3, 7), 10, ops="+-"), Puzzle((2, 5, 9), 1, ops="+-*/")]
    rows = [tokenizer.encode(f"Numbers {p.numbers}, target {p.target}.", add_special_tokens=False) for p in puzzles]
    encoded = _left_padded(rows, pad)
    engine = NativeRollout(model, tokenizer, 128, seed=3, dtype=torch.float32, constrain_answer=True, cuda_graphs=False,
                           batch_bucket=8, key_bucket=16)
    budget, n, max_tokens = 3, 4, 60
    sequences, finished = engine.generate(encoded, n, 1.0, max_tokens, pad, puzzles=puzzles, think_budget=budget)
    width = encoded["input_ids"].shape[1]
    closed = 0
    for r in range(len(puzzles) * n):
        puzzle = puzzles[r // n]
        tokens = sequences[r, width : width + finished[r]].tolist()
        allowed = engine.grammar.allowed_per_position(tokens, puzzle.numbers, puzzle.ops, budget)
        assert all(a is None or t in a for t, a in zip(tokens, allowed))
        assert engine.last_allowed[r] == allowed  # what the update recomputes, recorded as sampled
        text = "".join(engine.strings[t] for t in tokens)
        assert OPEN in text  # the think budget forces the answer open
        if CLOSE in text:
            closed += 1
            assert "".join(engine.strings[t] for t in tokens[:-1]).find(CLOSE) < 0  # stopped at the token that closed it
        else:
            assert len(tokens) == max_tokens or tokens[-1] in engine.eos
    assert closed > 0


def test_factored_grammar_samples_the_same_tokens(tokenizer):
    model = _llama(tokenizer, seed=1)
    pad = tokenizer.pad_token_id or tokenizer.eos_token_id
    puzzles = [Puzzle((3, 7), 10, ops="+-"), Puzzle((2, 5, 9), 1, ops="+-*/"), Puzzle((13, 1, 100, 4), 7, ops="*/")]
    rows = [tokenizer.encode(f"Numbers {p.numbers}, target {p.target}.", add_special_tokens=False) for p in puzzles]
    encoded = _left_padded(rows, pad)
    runs = []
    for factored, fast, gpu in ((False, False, False), (True, False, False), (False, True, False), (True, True, False), (False, False, True)):
        engine = NativeRollout(model, tokenizer, 128, seed=3, dtype=torch.float32, constrain_answer=True, cuda_graphs=False,
                               batch_bucket=8, key_bucket=16, factored_grammar=factored, grammar_fast_path=fast, grammar_gpu=gpu)
        assert engine.grammar.factored is factored and engine.grammar.interned is fast and engine.grammar_gpu is gpu
        run = []
        for budget in (3, 0):  # two calls: the second also checks the engine's generator is left where the old loop leaves it
            sequences, finished = engine.generate(encoded, 4, 1.0, 60, pad, puzzles=puzzles, think_budget=budget)
            run.append((sequences, torch.as_tensor(finished), engine.last_allowed))
        runs.append(run)
    for run in runs[1:]:  # the factored grammar, the fast path (interned states, MaskTable) and grammar_gpu sample the same tokens
        for a, b in zip(runs[0], run):
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2]
    assert any(a for row in runs[0][0][2] for a in row)


def test_gpu_grammar_tables_give_the_reference_allowed_sets(tokenizer):
    import random

    from rlvr_speedrun.constrained import AnswerGrammar, RequestConstraint, open_token_ids, token_strings
    from rlvr_speedrun.gpu_grammar import GrammarTables

    strings = token_strings(tokenizer)
    grammar = AnswerGrammar(strings, open_token_ids(tokenizer))
    vocab = len(strings) + 3  # ids past the tokenizer have no text, as in a padded embedding matrix
    eos = {tokenizer.eos_token_id}
    tables = GrammarTables(grammar, vocab, eos, "cpu")
    opener = tokenizer.encode(" " + OPEN, add_special_tokens=False)
    free = tokenizer.encode(" Let me think: 3 + 4 = 7.", add_special_tokens=False)
    puzzles = [Puzzle((3, 7), 10, ops="+-"), Puzzle((2, 5, 9), 1, ops="+-*/"), Puzzle((13, 1, 100, 4), 7, ops="*/"),
               Puzzle((25, 25, 2, 50), 3, ops="+-*/"), Puzzle((6, 60, 606, 0, 7), 5, ops="+-*/")]
    rng = random.Random(0)
    for budget, max_tokens in ((0, 40), (2, 40), (0, 12)):
        streams, rows = [], []
        for trial in range(40):
            pz = puzzles[trial % len(puzzles)]
            rc = RequestConstraint(grammar, pz.numbers, pz.ops, {}, budget)
            tokens = []
            plan = [] if budget else free[: rng.randrange(len(free))] + opener
            while len(tokens) < max_tokens:
                allowed = rc.allowed_ids(tokens)
                roll = rng.random()
                if allowed and roll < 0.85:
                    tid = rng.choice(allowed)
                elif plan and rc.state is None:
                    tid = plan.pop(0)
                elif roll < 0.9:
                    tid = rng.choice([len(strings), len(strings) + 2])  # no text: the state stays
                elif roll < 0.97:
                    tid = rng.choice(grammar.candidates)
                else:
                    tid = rng.randrange(len(strings))
                tokens.append(tid)
                if tid in eos or CLOSE in "".join(grammar.text(t) for t in tokens):
                    break
            streams.append(tokens)
            rows.append(pz)
        g = tables.batch(rows, 1, max_tokens, -1)
        logits = torch.zeros(len(rows), vocab)
        for s in range(max_tokens):
            masked = g.mask(logits, s, budget)
            tok = torch.tensor([t[s] if s < len(t) else 0 for t in streams])
            for r, t in enumerate(streams):
                if s < len(t):
                    want = RequestConstraint(grammar, rows[r].numbers, rows[r].ops, {}, budget).allowed_ids(t[:s]) or None
                    finite = tuple(torch.isfinite(masked[r]).nonzero().flatten().tolist())
                    assert finite == (want if want is not None else tuple(range(vocab)))
            g.advance(tok, s)
        lengths = g.lengths.tolist()
        assert lengths == [len(t) for t in streams]
        got = g.allowed_lists(lengths)
        for r, t in enumerate(streams):
            assert got[r] == grammar.allowed_per_position(t, rows[r].numbers, rows[r].ops, budget)
            assert g.tokens[r, : len(t)].tolist() == t
        assert sum(a is not None for row in got for a in row) > 60  # constrained positions checked


@pytest.mark.parametrize("reuse", [False, True, "gpu"])
def test_grpo_run_trains_with_the_native_backend(monkeypatch, tmp_path, tokenizer, reuse):
    import copy
    import json

    from rlvr_speedrun import grpo

    tokenizer = copy.deepcopy(tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token  # as load_tokenizer does
    model = _llama(tokenizer, seed=2)
    monkeypatch.setattr(grpo, "load_tokenizer", lambda _name: tokenizer)
    monkeypatch.setattr(grpo, "load_causal_model", lambda _name, _device, _dtype: (model, torch.device("cpu")))
    config = grpo.GRPOConfig(model="tiny", rollout_backend="native", constrain_answer=True, think_budget=4, group_size=2, prompts_per_step=2,
                             max_new_tokens=12, eval_max_new_tokens=12, max_steps=2, eval_every=2, eval_limit=2, kl_coef=0.0,
                             no_save=True, out_dir=str(tmp_path / "native"), reuse_sampler_allowed=bool(reuse), factored_grammar=reuse is True,
                             grammar_gpu=reuse == "gpu")
    if reuse:  # every row's sets as the sampler recorded them (factored grammar, or grammar_gpu) equal the recomputed ones
        real = grpo._allowed_tokens

        def checked(tokenizer, generated, attention, prompt_width, puzzles, think_budget=0, sampled=None):
            assert sampled is not None
            out = real(tokenizer, generated, attention, prompt_width, puzzles, think_budget, sampled)
            assert out == real(tokenizer, generated, attention, prompt_width, puzzles, think_budget)
            return out

        monkeypatch.setattr(grpo, "_allowed_tokens", checked)
    result = grpo.run(config)
    assert result["total_steps"] == 2
    assert len((tmp_path / "native" / "eval_log.jsonl").read_text().splitlines()) >= 1
    assert json.loads((tmp_path / "native" / "train_log.jsonl").read_text().splitlines()[-1])["step"] == 2


def test_allowed_tokens_recomputes_rows_whose_valid_tokens_are_not_the_sampled_prefix(tokenizer):
    from rlvr_speedrun import grpo

    puzzles = [Puzzle((3, 7), 10, ops="+-")] * 2
    generated = torch.tensor([[5, 6, 7, 8], [5, 6, 7, 8]])
    attention = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 1]])
    sampled = [["a", "b"], ["c", "d"]]  # stand-ins: row 0 matches its valid prefix, row 1 does not
    out = grpo._allowed_tokens(tokenizer, generated, attention, 1, puzzles, 0, sampled)
    assert out[0] == ["a", "b"]
    assert out[1] == grpo._allowed_tokens(tokenizer, generated, attention, 1, puzzles)[1]


def test_prefetch_replay_builds_the_inline_replay_batch(tokenizer):
    """prefetch_replay: the thread's batch (on the CPU, on the buffer's tokenizer copy) equals `_replay_batch` on a
    buffer holding the same entries, draw after draw with adds between them, allowed sets included."""
    import copy

    import numpy as np

    from rlvr_speedrun import grpo

    tokenizer = copy.deepcopy(tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token  # as load_tokenizer does
    config = grpo.GRPOConfig(model="tiny", sil_rows=3, constrain_answer=True, think_budget=6)
    texts = [f"so {OPEN}3+7{CLOSE}", f"{OPEN}(4*5)-6{CLOSE}", f"hmm 2 {OPEN}9-2", "no answer here"]
    entries = [(Puzzle(numbers, target, ops=ops, level=level), np.array(tokenizer.encode(text, add_special_tokens=False), dtype=np.int32))
               for (numbers, target, ops, level), text in zip([((3, 7), 10, "+-", "L1"), ((4, 5, 6), 14, "+-*", "L4"),
                                                               ((9, 2), 7, "+-", "L1"), ((1, 2), 3, "+", "L4")], texts)]
    inline, ahead = grpo._Replay(8, True, seed=3), grpo._Replay(8, True, seed=3)
    assert ahead.ahead(tokenizer, config).result() is None  # empty, as inline
    constrained = 0
    for i in range(6):
        for replay in (inline, ahead):
            replay.add(*entries[i % len(entries)])
        want = grpo._replay_batch(inline, tokenizer, config, torch.device("cpu"))
        got = ahead.ahead(tokenizer, config).result()
        assert torch.equal(got.ids, want.ids) and torch.equal(got.attention, want.attention)
        assert (got.prompt_width, got.prefix_len, got.allowed) == (want.prompt_width, want.prefix_len, want.allowed)
        constrained += sum(a is not None for row in want.allowed for a in row)
    assert constrained > 10 and ahead._pool is not None and ahead._tokenizer is not tokenizer



def test_native_log_mismatch_and_diag_every_log_their_fields(monkeypatch, tmp_path, tokenizer):
    import copy
    import json

    from rlvr_speedrun import grpo

    tokenizer = copy.deepcopy(tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = _llama(tokenizer, seed=2)
    monkeypatch.setattr(grpo, "load_tokenizer", lambda _name: tokenizer)
    monkeypatch.setattr(grpo, "load_causal_model", lambda _name, _device, _dtype: (model, torch.device("cpu")))
    config = grpo.GRPOConfig(model="tiny", rollout_backend="native", constrain_answer=True, think_budget=4, group_size=2, prompts_per_step=2,
                             max_new_tokens=12, eval_max_new_tokens=12, max_steps=2, eval_every=2, eval_limit=2, kl_coef=0.0,
                             no_save=True, out_dir=str(tmp_path / "diag"), log_mismatch=True, diag_every=2, sample_every=2)
    grpo.run(config)
    logs = [json.loads(line) for line in (tmp_path / "diag" / "train_log.jsonl").read_text().splitlines()]
    assert "diag_pos" not in logs[0] and "mismatch_k3" in logs[0]
    last = logs[-1]
    assert abs(last["mismatch_k1"]) < 1e-3 and last["mismatch_far"] == 0.0  # the sampler is the trained model (fp32, CPU)
    assert sum(last["diag_pos"]["tokens"]) > 0 and len(last["diag_pos"]["buckets"]) == 5
    assert sum(last["diag_mm_by_prob"]["tokens"]) == sum(last["diag_mm_by_entropy"]["tokens"]) > 0
    assert set(last["diag_seq_logratio"]) == {"q01", "q10", "q50", "q90", "q99", "max_abs"}
    assert set(last["diag_update_ratio"]) >= {"L0", "embed"} and all(0 <= v <= 1 for v in last["diag_bf16_lost"].values())
    assert any(key.endswith(".exp_avg_sq") for key in last["diag_opt_norm"])
    assert 0 <= last["diag_truncated"] <= 1 and last["diag_len_max"] <= 12
    assert last["diag_zero_all_right"] + last["diag_zero_all_wrong"] <= 2
    samples = [json.loads(line) for line in (tmp_path / "diag" / "samples.jsonl").read_text().splitlines()]
    assert samples and all(s["logprob"] <= 0 for s in samples)


def test_native_generate_returns_the_sampled_tokens_logprobs(tokenizer):
    model = _llama(tokenizer, seed=3)
    engine = NativeRollout(model, tokenizer, 64, seed=0, dtype=torch.float32, cuda_graphs=False, batch_bucket=4, key_bucket=8)
    ids = torch.tensor([[1, 5, 6, 7]])
    encoded = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    sequences, finished_at, lp = engine.generate(encoded, 3, 1.0, 6, 0, return_logprobs=True)
    assert lp.shape == (3, sequences.shape[1] - 4)
    with torch.no_grad():
        logits = model(sequences).logits[:, 3:-1].float()
    expect = torch.log_softmax(logits, -1).gather(2, sequences[:, 4:, None]).squeeze(2)
    valid = torch.arange(lp.shape[1])[None, :] < finished_at[:, None]
    assert torch.allclose(lp[valid], expect[valid], atol=1e-3) and (lp[~valid] == 0).all()
