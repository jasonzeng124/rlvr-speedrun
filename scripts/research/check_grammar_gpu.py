"""grammar_gpu equivalence on a GPU: the native sampler with the grammar on the device against the host grammar.

Builds the native sampler as `grpo.run` does (CUDA graphs on) from one checkpoint, twice: first with the config's
grammar settings, then with `grammar_gpu` on, each from the same seed. Each engine makes the same sequence of calls
from the dev set: sampled calls with a training step's rows (prompts_per_step x group_size, the config's temperature
and token limit, the engine's own generator, so the later calls also check that grammar_gpu leaves the generator
where the old loop leaves it), then greedy calls of --greedy-size dev puzzles. Sequences, finish points and the per-position allowed
sets (`last_allowed`) must be equal; the wall time and the constraint's host time (`mask_cpu`) of every call are
recorded. Only `eval_set` is read (the dev ladder in the configs that use this).

  python scripts/research/check_grammar_gpu.py --config <config.json> --model <checkpoint> --out <check.json>
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from dataclasses import fields
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rlvr_speedrun.grpo import GRPOConfig, _encode_prompts, _load_eval_set  # noqa: E402
from rlvr_speedrun.model_utils import load_causal_model, load_tokenizer  # noqa: E402


def _calls(engine, tokenizer, calls, config, device):
    out = []
    for puzzles, n, temperature, limit in calls:
        encoded, _ = _encode_prompts(tokenizer, puzzles, config, device, config.prompt_style)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sequences, lengths = engine.generate(encoded, n, temperature, limit, tokenizer.pad_token_id, puzzles=puzzles,
                                             think_budget=config.think_budget or 0)
        torch.cuda.synchronize()
        out.append({"sequences": sequences.cpu(), "lengths": lengths.cpu(), "allowed": engine.last_allowed,
                    "wall_s": time.perf_counter() - t0, "mask_cpu_s": engine.mask_cpu})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sampled", type=int, default=12, help="sampled calls of a training step's size")
    parser.add_argument("--greedy", type=int, default=1, help="greedy calls of --greedy-size puzzles")
    parser.add_argument("--greedy-size", type=int, default=500)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=JSON")
    args = parser.parse_args()
    loaded = json.loads(Path(args.config).read_text())
    for item in args.set:
        key, value = item.split("=", 1)
        loaded[key] = json.loads(value)
    names = {f.name for f in fields(GRPOConfig)}
    config = GRPOConfig(**{k: v for k, v in loaded.items() if k in names and v is not None})
    config.model, config.device = args.model, "cuda"
    assert config.constrain_answer and config.eval_set and "test" not in Path(config.eval_set).name, "the dev set only"
    tokenizer = load_tokenizer(config.model)
    puzzles = _load_eval_set(config)
    rng = random.Random(0)
    calls = [(rng.sample(puzzles, config.prompts_per_step), config.group_size, config.temperature, config.max_new_tokens)
             for _ in range(args.sampled)]
    limit = config.eval_max_new_tokens or config.max_new_tokens
    calls += [(puzzles[i * args.greedy_size : (i + 1) * args.greedy_size], 1, 0.0, limit) for i in range(args.greedy)]
    model, device = load_causal_model(config.model, config.device, "fp32" if config.master_fp32 else config.dtype)
    max_len = 512 + max(config.max_new_tokens, config.eval_max_new_tokens or 0)

    from rlvr_speedrun.fast_rollout import NativeRollout

    runs = {}
    for name, gpu in (("host", False), ("gpu", True)):
        engine = NativeRollout(model, tokenizer, max_len, config.seed, constrain_answer=True, factored_grammar=config.factored_grammar,
                               grammar_fast_path=config.grammar_fast_path, grammar_gpu=gpu)
        _calls(engine, tokenizer, calls[:1], config, device)  # warm-up (graphs, tables), then the same seed again
        engine.generator.manual_seed(config.seed)
        runs[name] = _calls(engine, tokenizer, calls, config, device)
        del engine
        torch.cuda.empty_cache()
    rows = []
    for i, (a, b) in enumerate(zip(runs["host"], runs["gpu"])):
        rows.append({"call": i, "rows": int(a["sequences"].shape[0]), "temperature": calls[i][2],
                     "same_sequences": bool(torch.equal(a["sequences"], b["sequences"])),
                     "same_lengths": bool(torch.equal(a["lengths"], b["lengths"])), "same_allowed": a["allowed"] == b["allowed"],
                     "constrained_positions": sum(x is not None for row in a["allowed"] for x in row),
                     "mean_length": float(a["lengths"].float().mean()),
                     "host_wall_s": a["wall_s"], "gpu_wall_s": b["wall_s"], "host_mask_cpu_s": a["mask_cpu_s"], "gpu_mask_cpu_s": b["mask_cpu_s"]})
        print(json.dumps(rows[-1]), flush=True)
    sampled = [r for r in rows if r["temperature"] > 0][1:]  # the first call per engine carries one-off costs
    summary = {"config": args.config, "model": args.model, "set": args.set, "gpu": torch.cuda.get_device_name(),
               "torch": torch.__version__, "all_equal": all(r["same_sequences"] and r["same_lengths"] and r["same_allowed"] for r in rows),
               "sampled_wall_s_median": {k: statistics.median(r[k + "_wall_s"] for r in sampled) for k in ("host", "gpu")},
               "sampled_mask_cpu_s_median": {k: statistics.median(r[k + "_mask_cpu_s"] for r in sampled) for k in ("host", "gpu")},
               "calls": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "calls"}, indent=1))
    if not summary["all_equal"]:
        raise SystemExit("grammar_gpu differs from the host grammar")


if __name__ == "__main__":
    main()
