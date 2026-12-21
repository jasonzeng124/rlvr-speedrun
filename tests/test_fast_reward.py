"""fast_reward: verify and partial_credit through the parse cache give the same results as without it."""

import random

from rlvr_speedrun import grpo
from rlvr_speedrun.countdown import Puzzle, generate_puzzles, verify


def _answers(puzzle: Puzzle, rng: random.Random) -> list[str]:
    nums = [str(n) for n in puzzle.numbers]
    out = [
        "no answer here",
        "<answer></answer>",
        "<answer>1 +</answer>",
        "<answer>(1</answer>",
        "<answer>1/0</answer>",
        f"<answer>{nums[0]} / ({nums[1]} - {nums[1]})</answer>",
        "<answer>import os</answer>",
        "<answer>2 ** 10</answer>",
        "<answer>" + "1+" * 300 + "1</answer>",
        f"<answer>{nums[0]} × {nums[1]} − {nums[0]} ÷ {nums[1]}</answer>",
        f"<answer>{' + '.join(nums)}</answer>",
        f"<answer>{nums[0]}</answer>",
        f"<answer>{' * '.join(nums + nums[:1])}</answer>",
        "<answer>7 * 8</answer>",
    ]
    if puzzle.solution:
        out += [f"<answer>{puzzle.solution}</answer>"] * 2
    for _ in range(20):
        order = nums[:]
        rng.shuffle(order)
        expr = order[0]
        for n in order[1:]:
            expr = f"({expr} {rng.choice('+-*/')} {n})"
        out.append(f"think <answer>{expr}</answer>")
    return out


def test_fast_reward_gives_the_same_verify_and_partial_credit():
    rng = random.Random(0)
    puzzles = generate_puzzles(3, 40) + [Puzzle((3, 5, 7), 8, ops="+-")]
    checked = 0
    for puzzle in puzzles:
        for text in _answers(puzzle, rng) * 2:  # the second pass hits the cache
            plain, cached = verify(text, puzzle), verify(text, puzzle, cache=True)
            assert vars(plain) == vars(cached)
            assert grpo.partial_credit(plain, puzzle) == grpo.partial_credit(cached, puzzle, cache=True)
            checked += 1
    assert checked > 1000


def test_fast_reward_is_off_by_default():
    assert grpo.GRPOConfig().fast_reward is False
