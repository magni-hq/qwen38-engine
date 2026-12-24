"""Block drafters (DSpine-b16, DFlash2) and the single-sequence speculative cycle as one CUDA graph.

Cycle: draft T - 1 tokens after the pending token, verify all T with the target, accept the matching prefix on the GPU,
refresh the drafter's context K/V from the target's hidden states. The host only reads finished tokens.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .batch import PAGE, Prefiller
from .model import BF16, EPS, F32, FFN, FP8, H, Fp8Linear, TreeCache
from .ops import attn_scratch, call
from .sample import GREEDY, Draft, Sampling, SamplingSlots, paths

NL, NQ, NKV, HD, TOPK, MASK = 5, 32, 8, 128, 16, 248070          # shared by both drafters


def rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    x32 = x.float()
    return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + EPS) * w.float()).to(x.dtype)


def top16(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """logits [M, V] BF16 -> (values f32, token ids), both [M, 16], best first."""
    M, V = logits.shape
    val, ids = torch.empty(M, TOPK, device=logits.device), torch.empty(M, TOPK, device=logits.device, dtype=torch.int64)
    call("top16", M, V, logits.contiguous(), val, ids)
    return val, ids


class Lin:
    """Drafter linear: BF16 until `freeze`, which switches it to static FP8 using the largest input seen so far. E4M3 keeps
    full relative precision over 14 octaves, so one scale per tensor is enough. Affects drafts only, never outputs."""

    def __init__(self, w: torch.Tensor):
        self.w, self.amax, self.fp8 = w, torch.zeros((), device=w.device), None

    def freeze(self) -> None:
        s = self.w.abs().max().item() / 448.0
        self.fp8 = Fp8Linear([((self.w.float() / s).to(FP8), 2.0 * self.amax.item() / 448.0, s)])
        self.w = None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.fp8 is not None:
            return self.fp8(x)
        self.amax = torch.maximum(self.amax, x.abs().max().float())
        return F.linear(x, self.w)


class Head:
    """Dequantized rows of the target's NVFP4 lm_head, for the candidate transition scores."""

    def __init__(self, files, index):
        g = lambda n: files[index[n]].get_tensor(n)                     # noqa: E731
        self.q = g("lm_head.weight").view(torch.uint8)
        self.s = g("lm_head.weight_scale").float() * g("lm_head.weight_scale_2")
        self.lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device=self.q.device)

    def rows(self, ids: torch.Tensor) -> torch.Tensor:
        q = self.q[ids]
        v = torch.stack([self.lut[(q & 15).long()], self.lut[(q >> 4).long()]], -1).flatten(-2)
        return v * self.s[ids].repeat_interleave(16, -1, output_size=H)


class Drafter:
    """What DSpine and DFlash2 share: a 5-layer Qwen3 block over context K/V projected from the target's hidden states."""

    T: int                                  # block size: the pending token plus T - 1 drafts
    PATHS: int                              # draft paths a single stream verifies per cycle
    WINDOW: int                             # sliding attention window
    CAUSAL: bool
    TARGET_LAYERS: tuple[int, ...]          # the drafter reads the target's output of these layers

    def __init__(self, path: str | Path, target, target_path: str | Path, max_len: int, device="cuda"):
        from safetensors import safe_open
        w = {}
        for f in sorted(Path(path).glob("*.safetensors")):
            with safe_open(f, "pt", device=str(device)) as h:
                w.update({k: h.get_tensor(k) for k in h.keys()})
        self.t, self.max_len, self.device = target, max_len, device
        L = [f"layers.{i}." for i in range(NL)]
        self.ln1 = [w[p + "input_layernorm.weight"] for p in L]
        self.ln2 = [w[p + "post_attention_layernorm.weight"] for p in L]
        self.qkv = [Lin(torch.cat([w[p + f"self_attn.{c}_proj.weight"] for c in "qkv"])) for p in L]
        self.o = [Lin(w[p + "self_attn.o_proj.weight"]) for p in L]
        self.qn = [w[p + "self_attn.q_norm.weight"] for p in L]
        self.kn = [w[p + "self_attn.k_norm.weight"] for p in L]
        self.gu = [Lin(torch.cat([w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]])) for p in L]
        self.down = [Lin(w[p + "mlp.down_proj.weight"]) for p in L]
        self.frozen = False
        # context K/V of all layers in one matmul: rows ordered layer, k then v
        self.ctx_kv = Lin(torch.cat([w[p + f"self_attn.{c}_proj.weight"] for p in L for c in "kv"]))
        self.ctx_kn = torch.stack(self.kn)[None, :, None, :]
        self.fc, self.hnorm, self.norm = Lin(w["fc.weight"]), w["hidden_norm.weight"], w["norm.weight"]
        self.alloc(1, max_len)
        self.inv_freq = 1.0 / (1e7 ** (torch.arange(0, HD, 2, device=device, dtype=F32) / HD))
        self.off = torch.arange(self.T, device=device)
        self._load(w, Path(target_path))

    def alloc(self, slots: int, max_len: int, pool=None) -> None:
        """(Re)size the context K/V: one region per sequence slot, or the pages of a batch.PagePool."""
        self.max_len, self.pool = max_len, pool
        self.where = pool.where if pool else (max_len, None)
        self.k = self.v = None
        shape = (pool.count, NKV, PAGE) if pool else (slots, NKV, max_len)
        self.k = torch.zeros(NL, *shape, HD, device=self.device, dtype=BF16)
        self.v = torch.zeros_like(self.k)
        self.grid = torch.arange(max_len, device=self.device)

    def at(self, T: int, paths: int) -> Drafter:
        """The same drafter, sharing weights and context K/V, with blocks of T. Its FP8 input ranges are those of the calibration, so do that with both."""
        d = copy.copy(self)
        d.T, d.PATHS, d.off = T, paths, torch.arange(T, device=self.device)
        return d

    def _load(self, w: dict, target_path: Path) -> None:
        raise NotImplementedError

    def scores(self, anchor: torch.Tensor, pos0: torch.Tensor, slots: torch.Tensor | None = None):
        """anchor [B] int64 at positions pos0 [B] -> for the T - 1 following tokens of each sequence, the scores of 16
        candidates after each of the previous step's 16 [B, T - 1, 16, 16], and the candidates [B, T - 1, 16]."""
        raise NotImplementedError

    def draft(self, anchor: torch.Tensor, pos0: torch.Tensor, samp: SamplingSlots, slots: torch.Tensor | None = None) -> Draft:
        """One path per sequence, drawn with its sampling settings."""
        score, cand = self.scores(anchor, pos0, slots)
        return samp.walk(score, cand, pos0.int(), torch.zeros_like(pos0, dtype=torch.int32) if slots is None else slots.int())

    def lins(self) -> list[Lin]:
        return self.qkv + self.o + self.gu + self.down + [self.fc, self.ctx_kv]

    def freeze(self) -> None:
        for lin in self.lins():
            lin.freeze()
        self.frozen = True

    def _rope(self, pos):
        a = pos.float()[:, None] * self.inv_freq
        a = torch.cat([a, a], -1)
        return a.cos(), a.sin()

    @staticmethod
    def _rot(x, cos, sin):
        a, b = x.chunk(2, -1)
        return (x.float() * cos + torch.cat([-b, a], -1).float() * sin).to(x.dtype)

    def context(self, aux: list[torch.Tensor], pos: torch.Tensor, slot: torch.Tensor | None = None) -> None:
        """Write context K/V for target rows at positions pos (slot 0 unless given). Rejected rows are overwritten before they are read."""
        if self.frozen:                                                 # the same steps, quantized straight from each tensor
            M, n = aux[0].shape[0], len(aux) * H
            q, q2 = self._new(n, FP8, M), self._new(H, FP8, M)
            for i, a in enumerate(aux):
                call("quant_rows8", M, H, n, a.contiguous(), self.fc.fp8.inv, q[:, i * H:])
            call("add_norm_q8", M, None, self.fc.fp8.mm(q), self.hnorm, 0.0, self.ctx_kv.fp8.inv, q2, None)
            kv = self.ctx_kv.fp8.mm(q2)
        else:
            kv = self.ctx_kv(rms_norm(self.fc(torch.cat(aux, -1)), self.hnorm))
        kv = kv.view(-1, NL, 2, NKV, HD)
        cos, sin = self._rope(pos)
        k = self._rot(rms_norm(kv[:, :, 0], self.ctx_kn), cos[:, None, None], sin[:, None, None])
        slot = torch.zeros_like(pos) if slot is None else slot
        if self.pool:                                                   # from slot and position to page and place in it
            slot, pos = self.pool.table[slot, pos // PAGE].long(), pos % PAGE
        self.k[:, slot, :, pos] = k                                     # [rows, layer, head, dim]
        self.v[:, slot, :, pos] = kv[:, :, 1]

    def _new(self, n: int, ty, M: int | None = None) -> torch.Tensor:
        return torch.empty(M or self.T, n, device=self.device, dtype=ty)

    def _block(self, anchor: torch.Tensor, pos0: torch.Tensor, slots: torch.Tensor | None = None):
        """Embeddings of [anchor, mask, ...] for each sequence and what attention needs: (positions, ends, slots) per row
        on the fused path; positions, rope and mask on the slow path (one sequence)."""
        B, T = anchor.shape[0], self.T
        pos = (pos0.long()[:, None] + self.off).reshape(-1)
        x = F.embedding(torch.cat([anchor[:, None], anchor.new_full((B, T - 1), MASK)], 1).reshape(-1), self.t.embed)
        if self.frozen:
            end = None if self.CAUSAL else (pos0.int() + T).repeat_interleave(T, output_size=B * T).contiguous()
            slots = pos0.new_zeros(1) if slots is None else slots
            return x, (pos.int(), end, slots.int().repeat_interleave(T, output_size=B * T).contiguous())
        hi = pos if self.CAUSAL else pos[-1:].expand(T)
        mask = (self.grid[None] <= hi[:, None]) & (self.grid[None] > pos[:, None] - self.WINDOW)
        return x, (pos, *self._rope(pos), mask)

    def _attend_fused(self, i: int, q_in: torch.Tensor, ctx) -> torch.Tensor:
        M, o = q_in.shape[0], self.o[i].fp8
        splits, acc, ts = attn_scratch(M // self.T, self.T, NQ, NKV, HD, q_in.device)
        q_out = self._new(NQ * HD, FP8, M)
        call("attn_rows_draft", M // self.T, self.T, self.qkv[i].fp8.mm(q_in), self.qn[i], self.kn[i], ctx[0], ctx[1], ctx[2],
             self._new(NQ * HD, BF16, M), self.k[i], self.v[i], *self.where, self.WINDOW, splits, acc, ts, o.inv, q_out)
        return o.mm(q_out)

    def _attend(self, i: int, x: torch.Tensor, ctx) -> torch.Tensor:
        T, (pos, cos, sin, mask) = self.T, ctx
        q, k, v = self.qkv[i](x).split([NQ * HD, NKV * HD, NKV * HD], -1)
        q = self._rot(rms_norm(q.view(T, NQ, HD), self.qn[i]), cos[:, None], sin[:, None])
        k = self._rot(rms_norm(k.view(T, NKV, HD), self.kn[i]), cos[:, None], sin[:, None])
        self.k[i, 0].index_copy_(1, pos, k.transpose(0, 1))
        self.v[i, 0].index_copy_(1, pos, v.view(T, NKV, HD).transpose(0, 1))
        g = NQ // NKV                                                   # g query heads share each K/V head
        o = F.scaled_dot_product_attention(q.transpose(0, 1).reshape(NKV, g * T, HD)[None], self.k[i],
                                           self.v[i], attn_mask=mask.repeat(g, 1)[None, None])
        return self.o[i](o.reshape(NQ, T, HD).transpose(0, 1).reshape(T, NQ * HD))


class DSpine(Drafter):
    """tencent/Qwen3.8-27B-DSpine-b16: causal block of 16, token-feedback injection after every layer."""

    PATHS, T, WINDOW, CAUSAL, TARGET_LAYERS = 4, 16, 8192, True, (1, 16, 31, 46, 61)

    def _load(self, w, target_path):
        from safetensors import safe_open
        idx = json.loads((target_path / "model.safetensors.index.json").read_text())["weight_map"]
        names = ("lm_head.weight", "lm_head.weight_scale", "lm_head.weight_scale_2")
        self.head = Head({idx[n]: safe_open(target_path / idx[n], "pt", device=str(self.device)) for n in names}, idx)
        b = "selected_prefix_bridge."
        early = w[b + "early_read_weights"]
        self.read = [early[i] for i in range(NL - 1)] + [w[b + "read_weight"]]
        self.write_w = list(w[b + "feature_write_weights"])
        self.code, self.msg = w[b + "codebook"], w[b + "prev.weight"]
        self.rgate, self.pgate, self.gbias = w[b + "gate.weight"], w[b + "predecessor_gate.weight"], w[b + "gate.bias"]
        self.sq = math.sqrt(self.code.shape[1])

    @staticmethod
    def _rms(x):
        return x.float().square().mean(-1, keepdim=True).clamp_min(torch.finfo(F32).tiny).sqrt()

    def _project(self, i, x):
        n = (x.float() / (self._rms(x) + 1e-6)).to(BF16)
        p = F.linear(n, self.read[i]).float()
        return (self.sq * p / (p.norm(dim=-1, keepdim=True) + 1e-6)).to(BF16)

    def _write(self, i, x, recv, pred, refine=False):
        ty = F32 if refine else BF16
        lin = lambda w, f: F.linear(f, w.to(ty)).float()                # noqa: E731
        gate = torch.sigmoid(F.linear(recv, self.rgate).float() + lin(self.pgate, pred) + self.gbias.float())
        r = x.float() + self._rms(x) * lin(self.write_w[i], (gate * lin(self.msg, pred)).to(ty))
        return r if refine else r.to(BF16)

    def _layer(self, i: int, x: torch.Tensor, ctx) -> torch.Tensor:
        if not self.frozen:
            x = x + self._attend(i, rms_norm(x, self.ln1[i]), ctx)
            a, u = self.gu[i](rms_norm(x, self.ln2[i])).chunk(2, -1)
            return x + self.down[i](F.silu(a) * u)
        q_in, qd, gu, down = self._new(H, FP8), self._new(FFN, FP8), self.gu[i].fp8, self.down[i].fp8
        call("add_norm_q8", self.T, None, x, self.ln1[i], 0.0, self.qkv[i].fp8.inv, q_in, None)
        h = self._attend_fused(i, q_in, ctx)
        call("add_norm_q8", self.T, h, x, self.ln2[i], 0.0, gu.inv, q_in, None)
        call("glu_q8", self.T, gu.mm(q_in), down.inv, qd)
        return x + down.mm(qd)

    def scores(self, anchor, pos0, slots=None):                          # one sequence only
        x, ctx = self._block(anchor, pos0)
        af = (self.code[anchor].float() * self.sq).to(BF16)
        for i in range(NL):
            pre = self._layer(i, x, ctx)
            f = self._project(i, pre)
            x = torch.cat([pre[:1], self._write(i, pre[1:], f[1:], torch.cat([af, f[1:-1]]))])
        cand = top16(self.t.lm_head(rms_norm(x[1:], self.norm)))[1]                     # [15, 16]
        pred = torch.cat([anchor.expand(1, TOPK), cand[:-1]])
        r = self._write(NL - 1, pre[1:, None], f[1:, None], self.code[pred].float() * self.sq, refine=True)
        r = r / (r.square().mean(-1, keepdim=True) + EPS).sqrt() * self.norm.float()
        return torch.einsum("nkh,njh->nkj", r, self.head.rows(cand))[None], cand[None]


class DFlash2(Drafter):
    """z-lab/Qwen3.8-27B-DFlash2: bidirectional block of 8, two-tap convolutions around attention and MLP."""

    PATHS, T, WINDOW, CAUSAL, TARGET_LAYERS = 6, 8, 2048, False, (5, 19, 33, 47, 61)
    LONG = (16, 4)                                                          # block length and paths of the second one in `pair`

    @classmethod
    def pair(cls, *args) -> list[Drafter]:
        """One drafter at two block lengths, for a Stream to switch between."""
        d = cls(*args)
        return [d, d.at(*cls.LONG)]

    def _load(self, w, target_path):
        L = [f"layers.{i}." for i in range(NL)]
        self.conv = [[(w[p + c + ".base_kernel"], Lin(w[p + c + ".kernel_projection.weight"]))
                      for c in ("attention_conv", "mlp_conv")] for p in L]
        s = "candidate_selector."
        self.sel_h = w[s + "hidden_projection.weight"]
        self.sel_p, self.sel_s = w[s + "predecessor_codebook"], w[s + "successor_codebook"]

    def lins(self):
        return super().lins() + [c[1] for layer in self.conv for c in layer]

    def _conv(self, x, coef, side, base, inv=None):
        """BF16 result, or FP8 for a linear whose input scale is 1 / inv."""
        out = torch.empty_like(x) if inv is None else torch.empty_like(x, dtype=FP8)
        call("conv2", x.shape[0], self.T, x, coef, side, base, inv or 0.0, out if inv is None else None,
             None if inv is None else out)
        return out

    def scores(self, anchor, pos0, slots=None):
        B, T = anchor.shape[0], self.T
        M = B * T
        x, ctx = self._block(anchor, pos0, slots)
        h = None
        for i in range(NL):
            (ba, pa), (bm, pm) = self.conv[i]
            if self.frozen:
                y, q, qd = self._new(H, BF16, M), self._new(H, FP8, M), self._new(FFN, FP8, M)
                gu, down = self.gu[i].fp8, self.down[i].fp8
                call("add_norm_q8", M, h, x, self.ln1[i], 0.0, pa.fp8.inv, q, y)
                c = pa.fp8.mm(q)
                h = self._attend_fused(i, self._conv(y, c, 0, ba, self.qkv[i].fp8.inv), ctx)
                call("add_norm_q8", M, self._conv(h, c, 1, ba), x, self.ln2[i], 0.0, pm.fp8.inv, q, y)
                c = pm.fp8.mm(q)
                call("glu_q8", M, gu.mm(self._conv(y, c, 0, bm, gu.inv)), down.inv, qd)
                h = self._conv(down.mm(qd), c, 1, bm)
            else:
                y = rms_norm(x, self.ln1[i])
                c = pa(y)
                x = x + self._conv(self._attend(i, self._conv(y, c, 0, ba), ctx), c, 1, ba)
                y = rms_norm(x, self.ln2[i])
                c = pm(y)
                a, u = self.gu[i](self._conv(y, c, 0, bm)).chunk(2, -1)
                x = x + self._conv(self.down[i](F.silu(a) * u), c, 1, bm)
        if self.frozen:
            x = x + h
        x = rms_norm(x.view(B, T, H)[:, 1:].reshape(-1, H), self.norm)
        unary, cand = top16(self.t.lm_head(x))
        unary, cand = unary.view(B, T - 1, TOPK), cand.view(B, T - 1, TOPK)
        pred = self.sel_p[torch.cat([anchor[:, None, None].expand(B, 1, TOPK), cand[:, :-1]], 1)].float()
        pred = pred * F.linear(x, self.sel_h).float().view(B, T - 1, 1, -1)
        return unary[:, :, None] + pred @ self.sel_s[cand].float().transpose(-1, -2), cand


def distinct(ds: list[Drafter]) -> list[Drafter]:
    """One drafter per context K/V: those made with `at` share theirs."""
    return list({id(d.k): d for d in reversed(ds)}.values())[::-1]


class StreamPrefiller(Prefiller):
    """Whole prompts for a Stream: fills slot 0 of its cache and the context of all its drafters."""

    ROWS = 32768                                                            # 2^31 / 34,816 outputs per row allows 61k

    def __init__(self, target, cache: TreeCache, drafters: list[Drafter], layers: tuple[int, ...]):
        super().__init__(target, cache, self.ROWS)
        self.ds, self.layers = drafters, layers

    def _aux(self):
        return dict.fromkeys(self.layers)

    def _context(self, aux, pos, slot) -> None:
        for d in distinct(self.ds):
            d.context([aux[i] for i in d.TARGET_LAYERS], pos.long())

    def _restart(self, slots) -> None:
        self.s.n_acc.zero_()
        self.s.ring.pend.zero_()


class Stream:
    """Speculative decoding of one sequence, greedy or sampled (sample.py); every step is a CUDA graph replay.

    A cycle verifies several draft paths at once. The target picks its own token after every row, greedily or by sampling, and
    the path that agrees with those picks for longest wins, so the output never depends on the drafts.

    With two drafters, both keep their context K/V current after every verify (cheap), so the host can pick the drafter
    for each cycle: the short-block one while few drafts are accepted, the long-block one while many are."""

    # Switch on the running mean of min(tokens kept, short block). Break-even is where the long block's extra accepted
    # tokens pay for its longer cycle, about 4.5 of 8; the gap between the two stops flapping.
    UP, DOWN, DECAY = 4.8, 4.2, 0.85
    # (context tokens, most draft paths): a second path adds 21% tokens per cycle and four more another 11%, but on a long past each
    # costs the target nearly a full attention pass. Six and two break even near 8,000 tokens.
    LEVELS = ((0, 6), (8000, 2))

    def __init__(self, target, *drafters: Drafter):
        self.t, self.ds = target, sorted(drafters, key=lambda d: d.T)
        T = self.T = self.ds[-1].T
        self.aux_layers = tuple(sorted({i for d in self.ds for i in d.TARGET_LAYERS}))
        self.c, self.samp = TreeCache(max(d.PATHS for d in self.ds), T, self.ds[0].max_len), SamplingSlots(1)
        self.tok = torch.zeros(1, T, dtype=torch.int64, device="cuda")
        self.anchor = torch.zeros(1, dtype=torch.int64, device="cuda")
        self.n_in = torch.ones(1, dtype=torch.int32, device="cuda")
        self.out = torch.zeros(T + 1, dtype=torch.int64, device="cuda")         # T target tokens, accepted count
        self.c.samp, self.c.cur = self.samp, self.anchor
        self.pre = StreamPrefiller(target, self.c, self.ds, self.aux_layers)
        self.g_pre, self.g_cyc = None, {}

    def calibrate(self, prompts: list[list[int]], cycles: int = 40) -> None:
        """Size the drafters' FP8 input ranges on real text, switch to the fused path, capture the graphs."""
        for one in distinct(self.ds):
            same = [d for d in self.ds if d.k is one.k]                     # one set of weights: ranges that cover all its block lengths
            for d in same:
                for ids in prompts:
                    self.prefill(ids)
                    for _ in range(cycles):
                        self._cycle(d)
            one.freeze()
            for d in same:
                d.frozen = True
        torch.cuda.empty_cache()
        self.capture(prompts[0])

    def capture(self, ids: list[int]) -> None:
        self.prefill(ids)
        shapes = [(i, j, d, min(k, d.PATHS), 47 if j else 16) for i, d in enumerate(self.ds) for j, (_, k) in enumerate(self.LEVELS)]
        for *_, d, k, splits in shapes:                                     # FlashInfer must see every batch size before a capture
            self._cycle(d, k, splits)
        self._prefill()
        self.g_pre = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g_pre):
            self._prefill()
        self.g_cyc = {}                                                     # (drafter, level) -> graph
        for i, j, d, k, splits in shapes:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.g_pre.pool()):
                self._cycle(d, k, splits)
            self.g_cyc[i, j] = g

    def _verify(self, tok, splits: int = 16):
        """tok [K, T]: K draft paths -> (the target's token after every row [K, T], drafter inputs by layer [K, T, H])."""
        aux, (K, T) = [], tok.shape
        logits = self.t.verify(tok, self.c, aux_layers=self.aux_layers, aux=aux, splits=splits)
        pos = (self.c.pos + self.c.off[:T]).repeat(K)
        top = self.samp.pick(logits, pos, torch.zeros_like(pos)).view(K, T)
        return top, {i: a.view(K, T, H) for i, a in zip(self.aux_layers, aux)}

    def _finish(self, top, by, win, n):
        """Keep n [1] tokens of path win [1]: state, drafter context, next pending token."""
        T = top.shape[1]
        self.c.adopt(win, n, T)
        pos = self.c.pos.long() + self.c.off[:T]
        for d in distinct(self.ds):
            d.context([by[i][win][0] for i in d.TARGET_LAYERS], pos)
        self.anchor.copy_(top[win, n - 1])

    def _prefill(self):
        """Up to T prompt tokens, n_in valid."""
        top, by = self._verify(self.tok)
        self._finish(top, by, torch.zeros_like(self.n_in, dtype=torch.int64), self.n_in.long())

    def _cycle(self, d: Drafter, K: int = 0, splits: int = 16):
        score, cand = d.scores(self.anchor, self.c.pos + self.c.n_acc)
        K = K or d.PATHS
        dr = paths(score[0], cand[0], K)                                    # [K, T - 1]
        top, by = self._verify(torch.cat([self.anchor.expand(K, 1), dr], 1), splits)
        # rows with the same tokens before them are one row to the output: take the target's pick from the first such path
        order = torch.arange(K, 0, -1, device="cuda")
        same = (dr[:, None] == dr[None]).int().cumprod(2)                   # [path, other path, tokens so far agree]
        first = (same * order[None, :, None]).argmax(1)
        top = torch.cat([top[:1, :1].expand(K, 1), top[:, 1:].gather(0, first)], 1)
        n = (dr == top[:, :-1]).int().cumprod(1).sum(1) + 1
        win = (n * K + order).argmax().view(1)
        self._finish(top, by, win, n[win])
        self.out[:d.T].copy_(top[win][0])
        self.out[-1:].copy_(n[win])

    def prefill(self, ids: list[int], sampling: Sampling = GREEDY, packed: bool = True) -> int:
        """Run the prompt -> its first new token. Short prompts replay the T-token verify graph; longer ones run `packed`,
        in one pass over the whole prompt."""
        T = self.T
        if packed and len(ids) > 2 * T:
            self.c.rewind()
            self.pre.prefill([(ids, 0)], [sampling])
            got, done = self.pre.ready                                      # the drafters' context is still being written
            done.synchronize()
            return int(got[0])
        self.samp.set([0], [sampling])
        self.c.reset()
        for i in range(0, len(ids), T):
            part = ids[i:i + T]
            self.tok.copy_(torch.tensor([part + [0] * (T - len(part))]))
            self.n_in.fill_(len(part))
            self.g_pre.replay() if self.g_pre else self._prefill()
        return self.anchor.item()

    def stream(self, ids: list[int], max_new: int, eos: tuple[int, ...], sampling: Sampling = GREEDY, ahead: int = 2):
        """Yield lists of new tokens, one list per cycle (the first holds the prefill's token). Cycles are queued `ahead`
        deep, so the GPU never waits for the host to read tokens."""
        first = self.prefill(ids, sampling)
        yield [first]
        ring = [(torch.empty(self.T + 1, dtype=torch.int64, pin_memory=True), torch.cuda.Event()) for _ in range(ahead)]

        def push(i):
            h, e = ring[i % ahead]
            self.g_cyc[which, sum(len(ids) + n >= c for c, _ in self.LEVELS) - 1].replay()
            h.copy_(self.out, non_blocking=True)
            e.record()
        n, done, last = 1, 0, first
        which, mean, short = 0, 3.0, 8                                  # UP and DOWN count out of 8, whatever the blocks
        try:
            if last in eos or n >= max_new:
                return
            for i in range(ahead):
                push(i)
            while True:
                h, e = ring[done % ahead]
                e.synchronize()
                r = h.tolist()
                mean = self.DECAY * mean + (1 - self.DECAY) * min(r[-1], short)
                if len(self.ds) > 1 and (mean > self.UP or mean < self.DOWN):
                    which = int(mean > self.UP)
                push(done + ahead)
                done += 1
                new = r[:r[-1]][:max_new - n]
                stop = next((i + 1 for i, t in enumerate(new) if t in eos), None)
                new = new[:stop]
                n += len(new)
                yield new
                if stop or n >= max_new:
                    return
        finally:
            torch.cuda.synchronize()                                    # queued cycles still write the ring

    def generate(self, ids: list[int], max_new: int, eos: tuple[int, ...], sampling: Sampling = GREEDY):
        """-> (tokens, tokens kept per cycle, seconds from the first token to the last)."""
        import time
        out, per, t0, t1 = [], [], None, 0.0
        for new in self.stream(ids, max_new, eos, sampling):
            t1 = time.perf_counter()
            t0 = t0 or t1
            out += new
            per.append(len(new))
        return out, per[1:], t1 - t0
