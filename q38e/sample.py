"""Sampling settings per sequence slot, and the two kernels that use them.

The target filters its logits with temperature, top-k and top-p. A draft d, drawn by the drafter from its own filtered
probabilities q, is accepted with probability min(1, p(d) / q(d)); on a rejection the token is drawn from max(p - q, 0).
Every emitted token is then distributed exactly as p, whatever the drafter proposes. All draws use the Gumbel trick with
noise hashed from (seed, position, token), so nothing random has to be kept on the device.

Ties at a top-k or top-p cutoff are all kept (logits are BF16, so ties are common)."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import NamedTuple

import torch

from .ops import call


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.0                                                # 0: greedy
    top_p: float = 1.0
    top_k: int = 0                                                          # 0: off
    seed: int | None = None                                                 # None: random

    @classmethod
    def from_request(cls, q: dict, defaults: dict) -> "Sampling":
        """OpenAI request fields over the checkpoint's generation_config. Raises ValueError for anything not supported."""
        neutral = {"min_p": 0, "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1, "n": 1}
        for k, v in neutral.items():
            if q.get(k) not in (None, v):
                raise ValueError(f"{k} is not supported")
        for k in ("stop", "logit_bias", "logprobs", "top_logprobs", "tools", "response_format"):
            if q.get(k):
                raise ValueError(f"{k} is not supported")

        def get(k, off):
            return next(v for v in (q.get(k), defaults.get(k), off) if v is not None)
        t, p, k, seed = float(get("temperature", 1.0)), float(get("top_p", 1.0)), int(get("top_k", 0)), q.get("seed")
        if not (t == 0 or 0.01 <= t <= 100) or not 0 < p <= 1 or k < -1:
            raise ValueError("temperature must be 0 or 0.01-100, top_p in (0, 1], top_k >= -1")
        return cls(t, p, max(k, 0), None if seed is None else int(seed))


GREEDY = Sampling()


class Draft(NamedTuple):
    tok: torch.Tensor                                                       # [B, S] int64
    q: torch.Tensor                                                         # [B, S, 16] the drafter's probabilities
    cand: torch.Tensor                                                      # [B, S, 16] of these tokens
    conf: torch.Tensor                                                      # [B, S] chance that drafts 0 .. s are accepted


class Layout(NamedTuple):
    """Rows of a step in which sequence b has len[b] rows from start[b]; seq and idx say where each row belongs."""
    start: torch.Tensor                                                     # all int32
    len: torch.Tensor
    seq: torch.Tensor
    idx: torch.Tensor


UNIFORM = (None,) * 4                                                       # the kernels' default: T rows per sequence


def allot(conf: torch.Tensor, M: int) -> Layout:
    """Share M rows among B sequences: one for each pending token, the rest to the most confident drafts of the batch.
    Confidence never increases along a sequence and ties go to the earlier draft, so whether a draft is kept never depends
    on what was drawn for it or after it (kernels.cu, walk): sampling stays exact."""
    B, S = conf.shape
    top = conf.t().reshape(-1).sort(descending=True, stable=True).indices[:M - B] % B
    n = torch.ones(B, device=conf.device, dtype=torch.int64).scatter_add_(0, top, torch.ones_like(top))
    end = n.cumsum(0)
    row = torch.arange(M, device=conf.device)
    seq = torch.searchsorted(end, row, right=True)
    start = end - n
    return Layout(start.int(), n.int(), seq.int(), (row - start[seq]).int())


class SamplingSlots:
    DRAFT_TEMP = 1.0                                                        # drafter temperature / request temperature

    def __init__(self, n: int, device="cuda"):
        self.temp, self.top_p = torch.zeros(n, device=device), torch.ones(n, device=device)
        self.draft_temp = torch.zeros(n, device=device)
        self.top_k = torch.zeros(n, device=device, dtype=torch.int32)
        self.seed = torch.zeros(n, device=device, dtype=torch.int64)

    def set(self, slots: list[int], s: list[Sampling]) -> None:
        def dev(x, ty):
            return torch.tensor(x, dtype=ty, pin_memory=True).to("cuda", non_blocking=True)
        i = dev(slots, torch.int64)
        self.temp.index_copy_(0, i, dev([x.temperature for x in s], torch.float32))
        self.draft_temp.index_copy_(0, i, dev([x.temperature * self.DRAFT_TEMP for x in s], torch.float32))
        self.top_p.index_copy_(0, i, dev([x.top_p for x in s], torch.float32))
        self.top_k.index_copy_(0, i, dev([x.top_k for x in s], torch.int32))
        seeds = [random.getrandbits(63) if x.seed is None else x.seed & (2 ** 63 - 1) for x in s]
        self.seed.index_copy_(0, i, dev(seeds, torch.int64))

    def pick(self, logits: torch.Tensor, pos: torch.Tensor, slot: torch.Tensor, draft: Draft | None = None,
             T: int = 0, rows: Layout = UNIFORM) -> torch.Tensor:
        """logits [M, V] BF16, the rows' input positions and slots [M] int32 -> next tokens [M] int64. With drafts, rows are
        T per sequence (or as `rows` says) and row i judges draft i: its output equals that draft exactly when it is accepted."""
        out = torch.empty(logits.shape[0], device=logits.device, dtype=torch.int64)
        d = (T, draft.tok.shape[1], *(x.contiguous() for x in draft[:3])) if draft else (0, 0, None, None, None)
        call("sample", logits.shape[0], logits.shape[1], logits.contiguous(), pos, slot, self.temp, self.top_p, self.top_k,
             self.seed, *d, out, *rows)
        return out

    def walk(self, score: torch.Tensor, cand: torch.Tensor, pos0: torch.Tensor, slot: torch.Tensor) -> Draft:
        """score [B, S, 16 predecessors, 16 successors] f32, candidates [B, S, 16] -> drafted path, the first token
        following input position pos0 [B] int32."""
        B, S = cand.shape[:2]
        out, cand = torch.empty(B, S, device=cand.device, dtype=torch.int64), cand.contiguous()
        q, conf = torch.empty(B, S, 16, device=cand.device), torch.empty(B, S, device=cand.device)
        call("walk", B, S, score.contiguous(), cand, pos0, slot, self.draft_temp, self.top_p, self.top_k, self.seed, out, q, conf)
        return Draft(out, q, cand, conf)


def paths(score: torch.Tensor, cand: torch.Tensor, K: int) -> torch.Tensor:
    """score [S, 16 predecessors, 16 successors], candidates [S, 16] -> the K most valuable paths [K, S], best first."""
    out = torch.empty(K, cand.shape[0], device=cand.device, dtype=torch.int64)
    call("paths", cand.shape[0], K, score.contiguous(), cand.contiguous(), out)
    return out
