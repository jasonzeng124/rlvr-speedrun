"""Score a checkpoint on the DEV ladder with the reference scorer (research only, never the test ladder).

    python scripts/research/dev_ladder_eval.py --model <dir> --out <json> [--temperature T] [--constrain] [--limit-per-level N]

Runs `rlvr_speedrun.ladder_confirm` unchanged (16 samples per puzzle, 1,024 tokens, the same
flags) with its puzzle file pointed at `data/ladder_v3_dev.jsonl`, so sampler choices can be
tuned on the dev ladder (RULES_v3: the test ladder is only for a record's final score). The
output's "test_set" field names the dev file.

Diagnosis only: an explicit `--max-new-tokens N` above 1,024 (at most 3,072) is allowed here, to
measure how many unfinished samples would finish given more room. That is not a v3 sampler, so
such a score can never stand for a record. Without the flag nothing changes.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rlvr_speedrun import benchmark, ladder_confirm  # noqa: E402

DIAG_MAX_NEW_TOKENS = 3072


def lift_token_cap(argv: list[str]) -> int:
    """Raise ladder_confirm's 1,024-token cap to an explicitly requested --max-new-tokens (dev only)."""
    requested = 0
    for i, arg in enumerate(argv):
        if arg == "--max-new-tokens" and i + 1 < len(argv):
            requested = int(argv[i + 1])
        elif arg.startswith("--max-new-tokens="):
            requested = int(arg.split("=", 1)[1])
    if requested > DIAG_MAX_NEW_TOKENS:
        raise SystemExit(f"--max-new-tokens is capped at {DIAG_MAX_NEW_TOKENS} for dev diagnosis")
    benchmark.V3_MAX_NEW_TOKENS = max(benchmark.V3_MAX_NEW_TOKENS, requested)
    return benchmark.V3_MAX_NEW_TOKENS


if __name__ == "__main__":
    benchmark.LADDER_TEST_PATH = benchmark.LADDER_DEV_PATH
    lift_token_cap(sys.argv[1:])
    ladder_confirm.main()
