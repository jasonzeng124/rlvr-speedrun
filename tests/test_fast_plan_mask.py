import random

import torch

from rlvr_speedrun import grpo
from rlvr_speedrun.grpo import GRPOConfig, _plan_update


def _batch(seed: int, rows: int = 48, prompt_width: int = 6, completion: int = 20):
    rng = random.Random(seed)
    generated = torch.randint(0, 50, (rows, prompt_width + completion))
    attention = torch.zeros_like(generated)
    sets = [tuple(rng.sample(range(50), rng.randint(1, 7))) for _ in range(12)] + [()]
    allowed = []
    for r in range(rows):
        n = rng.randint(0, completion)
        attention[r, rng.randint(0, 2) : prompt_width] = 1
        attention[r, prompt_width : prompt_width + n] = 1
        row = []
        for _ in range(n):
            u = rng.random()  # free text, a shared set, a fresh tuple, or a list
            row.append(None if u < 0.4 else rng.choice(sets) if u < 0.8 else tuple(rng.sample(range(50), 3)) if u < 0.9 else [rng.randint(0, 49)])
        allowed.append(row)
    return generated, attention, allowed


def _flat(index):
    out = []
    for m in index:
        out += [m.rows, m.width, *m.tokens, *(m.groups or ()), *(m.mask or ("no mask",))]
    return out


def test_fast_plan_mask_gives_the_same_index():
    for seed in range(6):
        generated, attention, allowed = _batch(seed)
        pw = 6
        valid = attention[:, pw:].bool()
        active = torch.arange(generated.shape[0]) if seed % 2 else torch.arange(0, generated.shape[0], 2)
        replay_gen, replay_att, replay_allowed = _batch(100 + seed, rows=10)
        replay_att[:, 6:] = (torch.arange(20).unsqueeze(0) < replay_att[:, 6:].sum(1, keepdim=True)).long()  # right-padded
        replayed = grpo._ReplayBatch(ids=replay_gen, attention=replay_att, prompt_width=6, prefix_len=0, allowed=replay_allowed)
        outs = []
        for on in (False, True):
            config = GRPOConfig(model="tiny", micro_batch_tokens=128 + 64 * seed, share_group_prompt=True, update_host_index=True,
                                fast_plan_mask=on)
            main, rep = _plan_update(valid, active, generated, attention, pw, 2, config, allowed if seed != 5 else None, replayed)
            outs.append(_flat(main) + ["replay"] + _flat(rep))
        assert len(outs[0]) == len(outs[1])
        assert any(isinstance(a, torch.Tensor) and a.numel() for a in outs[0])
        for a, b in zip(*outs):
            if isinstance(a, torch.Tensor):
                assert a.dtype == b.dtype and torch.equal(a, b)
            else:
                assert a == b


def test_fast_plan_mask_is_off_by_default():
    assert GRPOConfig(model="tiny").fast_plan_mask is False
