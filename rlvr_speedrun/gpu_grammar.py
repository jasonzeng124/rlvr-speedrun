"""The answer grammar as device tables, for the native sampler (`grammar_gpu`; LOG 2026-11-26).

r128's H200 profile spent 104 of the 161 ms of a step's sampling in the constraint's Python (`s_mask_cpu`): every
decoding step asks each row's `RequestConstraint` for its allowed set, and every step reads the sampled tokens back to
the host. Here each row's grammar state lives on the device and a decoding step masks, samples and steps the states
with a fixed set of table lookups, so the host only launches kernels.

A state of `constrained.step` is (remaining numbers, depth, mode, partial number, place in CLOSE, space flag). Tokens
without a digit never read the numbers themselves, only the state's *shape* (mode, how many numbers remain, depth,
place in CLOSE, space flag); inside a number such a token first completes the number and then carries on from the
operator shape with one number fewer (the reasoning of `AnswerGrammar._allowed_factored`). So:

- per shape, a row of allowed no-digit tokens and the shape each one leads to (built on the host by `feed`, once per
  shape and operator set);
- digit tokens (single digits in the vocabularies this supports) step a trie of the puzzle's numbers, allowed when a
  remaining number starts with the digits so far; the remaining numbers are a bitmask over the puzzle's number slots,
  and completing a number clears the lowest set slot that equals it (equal numbers are interchangeable);
- before the answer opens, a KMP automaton over token texts finds the first OPEN; the text after it in the same token
  (no digit in these vocabularies) gives the starting shape. A second one finds CLOSE for the stop rule.

`mask` and `advance` give the same allowed sets and the same next states as `RequestConstraint`, which the tests
check against `AnswerGrammar.allowed_per_position`. A position's allowed set is logged as a code (-1 free, -2 - k
the k-th forced OPEN token, else plain shape * 1024 + allowed digits as bits) and turned into the same tuples on the
host once a batch ends (`allowed_lists`).
"""

from __future__ import annotations

import torch

from .constrained import _DIGITS, CLOSE, OPEN, AnswerGrammar, feed

_MODES = ("operand", "number", "operator", "close", "done")


def _kmp(pattern: str, texts: list[str]):
    """For each state k (pattern[:k] matched) and token: the next state, or len(pattern) if the token completes the
    pattern, then the token's text after the completion (None if it does not complete it)."""
    fail = [0] * len(pattern)
    j = 0
    for i in range(1, len(pattern)):
        while j and pattern[i] != pattern[j]:
            j = fail[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        fail[i] = j
    alphabet = set(pattern)
    nxt = [[0] * len(texts) for _ in range(len(pattern))]
    rest: list[list] = [[None] * len(texts) for _ in range(len(pattern))]
    for t, text in enumerate(texts):
        if not text:  # an empty token adds no text: the state stays
            for k in range(len(pattern)):
                nxt[k][t] = k
            continue
        if alphabet.isdisjoint(text):
            continue
        for k in range(len(pattern)):
            j = k
            for c, ch in enumerate(text):
                while j and pattern[j] != ch:
                    j = fail[j - 1]
                if pattern[j] == ch:
                    j += 1
                if j == len(pattern):
                    rest[k][t] = text[c + 1 :]
                    break
            nxt[k][t] = j
    return nxt, rest


class GrammarTables:
    """The grammar's device tables for one tokenizer and vocabulary width; shapes are added as puzzles need them."""

    def __init__(self, grammar: AnswerGrammar, vocab: int, eos, device):
        self.grammar, self.vocab, self.device = grammar, vocab, torch.device(device)
        strings = grammar.strings
        texts = [strings[i] if i < len(strings) else "" for i in range(vocab)]
        cands = [i for i in grammar.candidates if i < vocab]
        self.plain_ids = [i for i in cands if _DIGITS.isdisjoint(strings[i])]
        digit_ids = [i for i in cands if not _DIGITS.isdisjoint(strings[i])]
        if any(len(strings[i]) != 1 for i in digit_ids):
            raise ValueError("grammar_gpu needs every candidate token with a digit to be a single digit")
        self.digit_ids = digit_ids
        kind = [0] * vocab  # 0: breaks an answer, 1: no digit, 2: a digit, 3: no text (the state stays)
        plain_index, digit_value = [0] * vocab, [0] * vocab
        for k, i in enumerate(self.plain_ids):
            kind[i], plain_index[i] = 1, k
        for i in digit_ids:
            kind[i], digit_value[i] = 2, int(strings[i])
        for i, text in enumerate(texts):
            if not text:
                kind[i] = 3
        on, orest = _kmp(OPEN, texts)
        cn, crest = _kmp(CLOSE, texts)
        self.suffixes: list[str] = []
        suffix_of: dict[str, int] = {}
        open_suffix = [[0] * vocab for _ in range(len(OPEN))]
        for k in range(len(OPEN)):
            for t, rest in enumerate(orest[k]):
                if rest is not None:
                    if not _DIGITS.isdisjoint(rest):
                        raise ValueError("grammar_gpu needs no digit after OPEN within a token")
                    if rest not in suffix_of:
                        suffix_of[rest] = len(self.suffixes)
                        self.suffixes.append(rest)
                    open_suffix[k][t] = suffix_of[rest]
        dev = self.device
        self.kind = torch.tensor(kind, dtype=torch.long, device=dev)
        self.plain_index = torch.tensor(plain_index, dtype=torch.long, device=dev)
        self.digit_value = torch.tensor(digit_value, dtype=torch.long, device=dev)
        self.digit_cols = torch.tensor(digit_ids, dtype=torch.long, device=dev)
        self.digit_of_col = torch.tensor([int(strings[i]) for i in digit_ids], dtype=torch.long, device=dev)
        self.open_next = torch.tensor(on, dtype=torch.long, device=dev)  # [len(OPEN), vocab]; len(OPEN) = opened
        self.open_suffix = torch.tensor(open_suffix, dtype=torch.long, device=dev)
        self.close_next = torch.tensor(cn, dtype=torch.long, device=dev)  # len(CLOSE) = closed
        is_eos = torch.zeros(vocab, dtype=torch.bool)
        is_eos[[e for e in eos if e < vocab]] = True
        self.is_eos = is_eos.to(dev)
        self.forced_rows = torch.zeros(len(grammar.open_ids), vocab, dtype=torch.bool)
        for k, i in enumerate(grammar.open_ids):
            self.forced_rows[k, i] = True
        self.forced_rows = self.forced_rows.to(dev)
        # shapes: id 0 allows nothing (a number that cannot complete); key (ops, mode, n, depth, closed, space)
        self._ids: dict = {}
        self._keys: list = [None]
        self._allowed: list[list[int]] = [[]]
        self._next: list[list[int]] = [[-1] * len(self.plain_ids)]
        self._digit_from = [0]  # 0: no digit, 1: a number starts (trie root), 2: the number goes on (row's node)
        self._digit_next = [0]
        self._to_operator = [0]
        self._is_number = [False]
        self._is_done = [False]
        self._built = 0  # shapes on the device
        self._tuples: dict = {}  # code -> the allowed ids tuple
        self._starts: dict = {}  # (ops, n) -> `start`

    def shape(self, ops: str, mode: str, n: int, depth: int, closed: int, space: bool) -> int:
        key = (ops, mode, n, depth, closed, space)
        sid = self._ids.get(key)
        if sid is not None:
            return sid
        sid = self._ids[key] = len(self._keys)
        self._keys.append(key)
        for table in (self._allowed, self._next, self._digit_from, self._digit_next, self._to_operator, self._is_number, self._is_done):
            table.append(None)
        self._allowed[sid], self._next[sid] = [], [-1] * len(self.plain_ids)
        self._digit_from[sid], self._digit_next[sid], self._to_operator[sid] = 0, 0, 0
        self._is_number[sid], self._is_done[sid] = mode == "number", mode == "done"
        if mode == "number":
            self._digit_from[sid], self._digit_next[sid] = 2, sid
            self._to_operator[sid] = self.shape(ops, "operator", n - 1, depth, 0, False) if n > 0 else 0
            return sid
        if mode == "operand":
            self._digit_from[sid], self._digit_next[sid] = 1, self.shape(ops, "number", n, depth, 0, False)
        if mode == "done":
            return sid
        state = (tuple(str(i) for i in range(n)), depth, mode, "", closed, space)  # no-digit tokens never read the numbers
        strings = self.grammar.strings
        for k, i in enumerate(self.plain_ids):
            after = feed(state, strings[i], ops)
            if after is not None:
                self._allowed[sid].append(i)
                self._next[sid][k] = self.shape(ops, after[2], len(after[0]), after[1], after[4], after[5])
        return sid

    def start(self, ops: str, n: int) -> list[int]:
        """Per OPEN suffix: the shape after it from a puzzle with `n` numbers, -1 if it breaks the answer."""
        out = self._starts.get((ops, n))
        if out is not None:
            return out
        out = self._starts[(ops, n)] = []
        for rest in self.suffixes:
            after = feed((tuple(str(i) for i in range(n)), 0, "operand", "", 0, False), rest, ops)
            out.append(-1 if after is None else self.shape(ops, after[2], len(after[0]), after[1], after[4], after[5]))
        return out

    def _sync(self) -> None:
        if self._built == len(self._keys):
            return
        dev, s = self.device, len(self._keys)
        allowed = torch.zeros(s, self.vocab, dtype=torch.bool)
        for sid, ids in enumerate(self._allowed):
            if ids:
                allowed[sid, ids] = True
        self.plain_allowed = allowed.to(dev)
        self.plain_count = allowed.sum(1).to(dev)
        self.plain_next = torch.tensor(self._next, dtype=torch.long, device=dev)
        self.digit_from = torch.tensor(self._digit_from, dtype=torch.long, device=dev)
        self.digit_next = torch.tensor(self._digit_next, dtype=torch.long, device=dev)
        self.to_operator = torch.tensor(self._to_operator, dtype=torch.long, device=dev)
        self.is_number = torch.tensor(self._is_number, dtype=torch.bool, device=dev)
        self.is_done = torch.tensor(self._is_done, dtype=torch.bool, device=dev)
        self._built = s

    def allowed_tuple(self, code: int):
        """The allowed ids tuple a logged code stands for (None: free text)."""
        if code == -1:
            return None
        if code < -1:
            return self.grammar._forced[-2 - code]
        out = self._tuples.get(code)
        if out is None:
            shape, bits = divmod(code, 1024)
            ids = list(self._allowed[shape])
            ids += [i for i in self.digit_ids if bits >> int(self.grammar.strings[i]) & 1]
            out = self._tuples[code] = tuple(sorted(ids))
        return out

    def batch(self, puzzles, n: int, max_tokens: int, pad_id: int) -> GrammarBatch:
        return GrammarBatch(self, puzzles, n, max_tokens, pad_id)


class GrammarBatch:
    """The grammar state of every row of one `generate` call (rows r * n .. r * n + n - 1 are puzzle r's)."""

    def __init__(self, tables: GrammarTables, puzzles, n: int, max_tokens: int, pad_id: int):
        self.t = t = tables
        dev = t.device
        slots = [[str(x) for x in pz.numbers] for pz in puzzles]
        if any(not s or not s.isdigit() for row in slots for s in row) or max(len(row) for row in slots) > 62:
            raise ValueError("grammar_gpu needs at most 62 non-negative numbers per puzzle")
        tries = []
        for row in slots:
            child, pref, end = [[-1] * 10], [(1 << len(row)) - 1], [0]
            for k, number in enumerate(row):
                node = 0
                for ch in number:
                    d = int(ch)
                    if child[node][d] < 0:
                        child[node][d] = len(child)
                        child.append([-1] * 10)
                        pref.append(0)
                        end.append(0)
                    node = child[node][d]
                    pref[node] |= 1 << k
                end[node] |= 1 << k
            tries.append((child, pref, end))
        m = max(len(c) for c, _, _ in tries)
        child = torch.full((len(puzzles), m, 10), -1, dtype=torch.long)
        pref = torch.zeros(len(puzzles), m, dtype=torch.long)
        end = torch.zeros(len(puzzles), m, dtype=torch.long)
        for p, (c, f, e) in enumerate(tries):
            child[p, : len(c)] = torch.tensor(c, dtype=torch.long)
            pref[p, : len(f)] = torch.tensor(f, dtype=torch.long)
            end[p, : len(e)] = torch.tensor(e, dtype=torch.long)
        starts = torch.tensor([t.start(pz.ops, len(row)) for pz, row in zip(puzzles, slots)], dtype=torch.long)
        t._sync()
        b = len(puzzles) * n
        self.n, self.max_tokens, self.pad_id = n, max_tokens, pad_id
        self.child, self.pref, self.end = child.to(dev), pref.to(dev), end.to(dev)
        self.starts = starts.to(dev)
        self.pz = torch.arange(len(puzzles), device=dev).repeat_interleave(n)
        self.rem = pref[:, 0].to(dev).repeat_interleave(n)
        self.phase = torch.zeros(b, dtype=torch.long, device=dev)  # 0: before OPEN, 1: in the answer, 2: free
        self.shape = torch.zeros(b, dtype=torch.long, device=dev)
        self.node = torch.zeros(b, dtype=torch.long, device=dev)
        self.open_k = torch.zeros(b, dtype=torch.long, device=dev)
        self.close_k = torch.zeros(b, dtype=torch.long, device=dev)
        self.alive = torch.ones(b, dtype=torch.bool, device=dev)
        self.lengths = torch.zeros(b, dtype=torch.long, device=dev)
        self.tokens = torch.full((b, max_tokens), pad_id, dtype=torch.long, device=dev)
        self.codes = torch.full((b, max_tokens), -1, dtype=torch.long, device=dev)
        self.bits = 1 << torch.arange(10, device=dev)

    def mask(self, logits: torch.Tensor, s: int, think_budget: int = 0) -> torch.Tensor:
        """The logits with every id outside each constrained row's allowed set at -inf; logs the sets' codes."""
        t = self.t
        shape, node, rem, pz = self.shape, self.node, self.rem, self.pz
        em = self.end[pz, node] & rem  # the remaining slots equal to the number so far
        plain = torch.where(t.is_number[shape], torch.where(em != 0, t.to_operator[shape], 0), shape)
        dfrom = t.digit_from[shape]
        child = self.child[pz, torch.where(dfrom == 2, node, 0)]  # [b, 10]
        ok = (dfrom != 0).unsqueeze(1) & (child >= 0) & ((self.pref[pz.unsqueeze(1), child.clamp_min(0)] & rem.unsqueeze(1)) != 0)
        keep = t.plain_allowed[plain]
        keep[:, t.digit_cols] |= ok[:, t.digit_of_col]
        constrained = (self.phase == 1) & ((t.plain_count[plain] > 0) | ok.any(1))
        code = torch.where(constrained, plain * 1024 + (ok.long() * self.bits).sum(1), -1)
        k = s - (think_budget or 0)
        if think_budget and 0 <= k < len(t.grammar.open_ids):
            pre = self.phase == 0
            keep = torch.where(pre.unsqueeze(1), t.forced_rows[k], keep)
            constrained = constrained | pre
            code = torch.where(pre, -2 - k, code)
        self.codes[:, s] = code
        self._step = (em, plain, dfrom, child, ok)
        return logits.masked_fill(constrained.unsqueeze(1) & ~keep, float("-inf"))

    def advance(self, tok: torch.Tensor, s: int) -> None:
        """Take each live row's sampled token at step `s` (after `mask` for the same step)."""
        t = self.t
        em, plain, dfrom, child, ok = self._step
        alive, phase, shape = self.alive, self.phase, self.shape
        self.tokens[:, s] = torch.where(alive, tok, self.pad_id)
        self.lengths += alive.long()
        close_k = t.close_next[self.close_k, tok]
        stop = t.is_eos[tok] | (close_k == len(CLOSE)) | (self.lengths >= self.max_tokens)
        kind = t.kind[tok]
        # before OPEN
        open_k = t.open_next[self.open_k, tok]
        start = self.starts[self.pz, t.open_suffix[self.open_k, tok]]
        opened = open_k == len(OPEN)
        start_ok = opened & (start >= 0) & ~t.is_done[start.clamp_min(0)]
        # in the answer
        d = t.digit_value[tok]
        dchild = child.gather(1, d.unsqueeze(1)).squeeze(1)
        dok = (kind == 2) & ok.gather(1, d.unsqueeze(1)).squeeze(1)
        pnext = t.plain_next[plain, t.plain_index[tok]]
        pok = (kind == 1) & (pnext >= 0)
        same = kind == 3
        new_shape = torch.where(dok, t.digit_next[shape], torch.where(pok, pnext, shape))
        stays = (dok | pok | same) & ~t.is_done[new_shape]
        completes = pok & t.is_number[shape]
        new_rem = torch.where(completes, self.rem & ~(em & -em), self.rem)
        new_node = torch.where(dok, dchild, torch.where(same, self.node, 0))
        pre, ans = phase == 0, phase == 1
        next_phase = torch.where(pre, torch.where(opened, torch.where(start_ok, 1, 2), 0), torch.where(ans & stays, 1, 2))
        next_shape = torch.where(pre, torch.where(start_ok, start, 0), torch.where(ans & stays, new_shape, 0))
        next_node = torch.where(ans & stays, new_node, 0)
        self.phase = torch.where(alive, next_phase, phase)
        self.shape = torch.where(alive, next_shape, shape)
        self.node = torch.where(alive, next_node, self.node)
        self.rem = torch.where(alive & ans, new_rem, self.rem)
        self.open_k = torch.where(alive & pre & ~opened, open_k, self.open_k)
        self.close_k = torch.where(alive & (close_k < len(CLOSE)), close_k, 0)  # a stopped row's place is never read
        self.alive = alive & ~stop

    def allowed_lists(self, lengths: list[int]) -> list[list]:
        """Per row, the allowed ids at each of its positions, as `RequestConstraint` gives them (None: free)."""
        codes = self.codes.tolist()
        get = self.t.allowed_tuple
        return [[get(c) for c in row[:length]] for row, length in zip(codes, lengths)]
