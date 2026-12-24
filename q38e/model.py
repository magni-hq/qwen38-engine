"""Qwen3.8-27B (NVFP4 MLP + lm_head, FP8 attention and GDN projections): weights, caches and the decode step.

One call of `Model.step` runs one token for each of B sequences. It allocates nothing the caller keeps, has no host
sync, and takes all per-step inputs from device tensors, so a whole step can be captured in one CUDA graph.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .ops import attn_scratch, call

H, FFN, VOCAB, NL = 5120, 17408, 248320, 64
NQ, NKV, HD = 24, 4, 256                   # gated full attention (every 4th layer)
GK, GV, GD, CONV_W = 16, 48, 128, 4        # GDN: q/k heads, v heads, head dim, conv width
QKV = (2 * GK + GV) * GD                   # 10240 conv channels
ROT = 64                                   # rotary dims of the 256-dim head (partial_rotary_factor 0.25)
EPS = 1e-6
BF16, F32, FP8 = torch.bfloat16, torch.float32, torch.float8_e4m3fn


def is_attn(i: int) -> bool:
    return i % 4 == 3


def swizzle_scales(s: torch.Tensor) -> torch.Tensor:
    """[N, K/16] block scales -> the tensor-core layout FlashInfer's FP4 GEMMs read (128x4 tiles, rows split 4x32)."""
    n, k = s.shape
    if n % 128 or k % 4:
        raise ValueError(f"scale shape {tuple(s.shape)} needs padding")
    r = s.view(torch.uint8).reshape(n // 128, 4, 32, k // 4, 4).permute(0, 3, 2, 1, 4).contiguous()
    return r.reshape(n, k).view(FP8)


def unswizzle_scales(s: torch.Tensor) -> torch.Tensor:
    n, k = s.shape
    return s.view(torch.uint8).reshape(n // 128, k // 4, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(n, k).view(FP8)


def glu_order(ffn: int, device="cuda") -> torch.Tensor:
    """Which row of [gate; up] goes where for glu.cu. In 128 columns a warp owns every other 16; its first four groups of 8 hold 16 features'
    gate 0-7, gate 8-15, up 0-7 and up 8-15, its next four the next 16 features'."""
    c = torch.arange(2 * ffn, device=device)
    warp, g = c // 16 % 2, c % 128 // 32 * 2 + c // 8 % 2
    feature = c // 128 * 64 + (warp * 2 + g // 4) * 16 + g % 2 * 8 + c % 8
    return feature + g % 4 // 2 * ffn


class Fp8Linear:
    """Static per-tensor FP8. Fused shards keep their own weight scale, applied to their output slice (no requant)."""

    def __init__(self, shards: list[tuple[torch.Tensor, float, float]]):
        ins = {s[1] for s in shards}
        if len(ins) != 1:
            raise ValueError(f"fused FP8 shards disagree on input_scale: {ins}")
        self.input_scale = ins.pop()
        self.w = torch.cat([s[0] for s in shards]).contiguous()
        dev = self.w.device
        self.inv = 1.0 / self.input_scale
        self.shard_scales = [s[2] for s in shards]
        self.sa = torch.tensor(self.input_scale, device=dev, dtype=F32)
        self.sb = torch.tensor(shards[0][2], device=dev, dtype=F32)
        self.post, o = [], 0
        for w, _, ws in shards:
            if ws != shards[0][2]:
                self.post.append((o, o + w.shape[0], ws / shards[0][2]))
            o += w.shape[0]

    def mm(self, q: torch.Tensor) -> torch.Tensor:
        """Quantized rows in, BF16 out; `post` slice scales are NOT applied (the fused kernels fold them in)."""
        return torch._scaled_mm(q, self.w.t(), scale_a=self.sa, scale_b=self.sb, out_dtype=BF16)

    def ratio(self, i: int) -> float:
        """Output scale of shard i relative to shard 0."""
        return self.shard_scales[i] / self.shard_scales[0]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        y = self.mm((x.float() * self.inv).clamp_(-448.0, 448.0).to(FP8))
        for a, b, r in self.post:
            y[:, a:b].mul_(r)
        return y


class Fp4Linear:
    """NVFP4 weights, NVFP4 activations (dynamic block scales, static global scale)."""

    def __init__(self, shards: list[tuple[torch.Tensor, torch.Tensor, float, float]], backend: str = "cute-dsl"):
        ins = {s[2] for s in shards}
        if len(ins) != 1:
            raise ValueError(f"fused NVFP4 shards disagree on input_scale: {ins}")
        dev = shards[0][0].device
        in_s = ins.pop()
        g0 = shards[0][3]
        self.w = torch.cat([s[0] for s in shards]).contiguous()
        self.ws = torch.cat([swizzle_scales(s[1]) for s in shards]).contiguous()
        self.inv = 1.0 / in_s
        self.gsf = torch.tensor(self.inv, device=dev, dtype=F32)
        self.alpha = torch.tensor(in_s * g0, device=dev, dtype=F32)
        self.backend = backend
        self.post, o = [], 0
        for w, _, _, g in shards:
            if g != g0:
                self.post.append((o, o + w.shape[0], g / g0))
            o += w.shape[0]

    # rows from which vLLM's CUTLASS kernel is 4 to 8% faster on this card (prompt passes; steps of 128 sequences use 512); None: never
    BIG = None

    def mm(self, q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        if self.BIG is not None and q.shape[0] >= self.BIG:
            from vllm import _custom_ops
            return _custom_ops.cutlass_scaled_fp4_mm(q, self.w, s.view(FP8), self.ws.view(FP8), self.alpha, BF16)
        import flashinfer
        return flashinfer.mm_fp4(q, self.w.T, s, self.ws.T, self.alpha, BF16, None, backend=self.backend)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        import flashinfer
        y = self.mm(*flashinfer.fp4_quantize(x, self.gsf, 16, False, True))
        for a, b, r in self.post:
            y[:, a:b].mul_(r)
        return y


class GluLinear(Fp4Linear):
    """gate_proj and up_proj with their rows in glu_order. `glu` goes on to down_proj's input; `mm` leaves the outputs in that order."""
    FUSED = 128                                                             # rows from which one kernel (glu.cu) beats two; the bytes are the same

    def __init__(self, shards):
        super().__init__(shards)
        if self.post:
            raise ValueError("gate_proj and up_proj have different weight scales")
        self.order = glu_order(self.w.shape[0] // 2, self.w.device)
        self.w, self.ws = self.w[self.order].contiguous(), swizzle_scales(unswizzle_scales(self.ws)[self.order]).contiguous()
        self.scale = float(self.alpha)

    def glu(self, q: torch.Tensor, s: torch.Tensor, inv: float, d: torch.Tensor, ds: torch.Tensor) -> None:
        """silu(gate) * up of the rows q, s -> NVFP4 rows d, ds for down_proj, whose input scale is 1 / inv."""
        M = q.shape[0]
        if M >= self.FUSED:
            call("glu_mm", M, self.w.shape[0], self.w.shape[1] * 2, q, s, self.w, self.ws, self.scale, inv, d, ds)
        else:
            call("glu_q4", M, self.mm(q, s), inv, d, ds)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        y = super().__call__(x)
        return torch.empty_like(y).index_copy_(1, self.order, y)


try:                                                                        # in vLLM's environment, which the engine needs anyway
    import vllm._custom_ops  # noqa: F401
    Fp4Linear.BIG = 1024
except Exception:  # noqa: BLE001
    pass


@dataclass
class Layer:
    ln1: torch.Tensor
    ln2: torch.Tensor
    gate_up: GluLinear
    down: Fp4Linear
    inp: Fp8Linear            # q+k+v (attention) or q+k+v+z (GDN), fused
    out: Fp8Linear
    q_norm: torch.Tensor | None = None
    k_norm: torch.Tensor | None = None
    w_ba: torch.Tensor | None = None
    conv_w: torch.Tensor | None = None
    conv_b: torch.Tensor | None = None
    a_log: torch.Tensor | None = None
    dt_bias: torch.Tensor | None = None
    g_norm: torch.Tensor | None = None


class Cache:
    """Per-sequence state: BF16 KV for the 16 attention layers, FP32 recurrent + BF16 conv state for the 48 GDN layers."""

    def __init__(self, batch: int, max_len: int, device="cuda"):
        self.batch, self.max_len = batch, max_len
        na, ng = NL // 4, NL - NL // 4
        self.k = torch.zeros(na, batch, NKV, max_len, HD, device=device, dtype=BF16)
        self.v = torch.zeros_like(self.k)
        self.ssm = torch.zeros(ng, batch, GV, GD, GD, device=device, dtype=F32)
        self.conv = torch.zeros(ng, batch, CONV_W - 1, QKV, device=device, dtype=BF16)
        self.pos = torch.zeros(batch, device=device, dtype=torch.int32)
        self.slots = torch.arange(batch, device=device, dtype=torch.int32)

    def reset(self) -> None:
        for t in (self.ssm, self.conv, self.pos):
            t.zero_()


def gdn_state(layers: int, slots: int, half: bool, device) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Recurrent state and, when stored in 16 bits (kernels.cu, State), its per-row scales [layers, slots, heads, 128]."""
    if not half:
        return torch.zeros(layers, slots, GV, GD, GD, device=device, dtype=F32), None
    return (torch.zeros(layers, slots, GV, GD, GD, device=device, dtype=torch.int16),
            torch.zeros(layers, slots, GV, GD, device=device, dtype=F32))


class Ring:
    """Per-slot journal of accepted but uncommitted GDN tokens (kernels.cu, gdn_conv / gdn_rule). Call `begin` before a
    verify step and `end` after it; set `n_acc` to the number of that step's tokens that were accepted."""

    def __init__(self, layers: int, slots: int, T: int, lim: int, device="cuda"):
        if lim - 1 + T > 16:
            raise ValueError("gdn_rule replays at most 16 tokens")
        self.R, self.lim = lim - 1 + 2 * T, lim
        z = dict(device=device, dtype=F32)
        self.kn = torch.zeros(layers, slots, self.R, GK * GD, **z)
        self.gate = torch.zeros(layers, slots, self.R, GV, 2, **z)
        self.delta = torch.zeros(layers, slots, self.R, GV * GD, **z)
        self.base, self.pend, self.n_acc = (torch.zeros(slots, device=device, dtype=torch.int32) for _ in range(3))

    def begin(self, slots: torch.Tensor | None = None) -> None:
        i = slice(None) if slots is None else slots
        self.pend[i] = self.pend[i] + self.n_acc[i]

    def end(self, slots: torch.Tensor | None = None) -> None:
        i = slice(None) if slots is None else slots
        b, p = self.base[i], self.pend[i]
        done = p >= self.lim
        self.base[i] = torch.where(done, (b + p) % self.R, b)
        self.pend[i] = torch.where(done, 0, p)


class SpecCache:
    """State for `Model.verify`: T tokens per sequence per step, committed lazily from `n_acc` on a later step.

    `pos` is the number of accepted tokens as of the last step's start; `n_acc[b]` (device, int32) is how many of the
    last step's T tokens were accepted. Set it after every step; the GPU does the rest, with no state copies."""

    def __init__(self, batch: int, T: int, max_len: int, half: bool = False, device="cuda"):
        self.batch, self.T, self.max_len = batch, T, max_len
        na, ng = NL // 4, NL - NL // 4
        self.k = torch.zeros(na, batch, NKV, max_len, HD, device=device, dtype=BF16)
        self.v = torch.zeros_like(self.k)
        self.ssm, self.scale = gdn_state(ng, batch, half, device)
        self.hist = torch.zeros(ng, batch, 3 + T, QKV, device=device, dtype=BF16)
        self.ring = Ring(ng, batch, T, 1, device)
        self.n_acc = self.ring.n_acc
        self.pos = torch.zeros(batch, device=device, dtype=torch.int32)
        self.off = torch.arange(T, device=device, dtype=torch.int32)
        self.seqs = torch.arange(batch, device=device, dtype=torch.int32)
        self.slots = self.seqs.repeat_interleave(T).contiguous()

    def route(self, B: int, T: int):
        if T != self.T and B != 1:
            raise ValueError("a shorter step is only laid out for one sequence")
        return self.seqs, self.slots[:B * T], (None, None), (None, None), None

    def end(self) -> None:
        self.ring.end()

    def reset(self) -> None:
        for t in (self.ssm, self.hist, self.pos, self.n_acc, self.ring.pend):
            t.zero_()


class TreeCache:
    """One sequence whose next tokens are verified along up to K draft paths at once. The paths share the K/V before the step
    (slot 0; path b writes its own rows to slot 1 + b) and one recurrent state. What a step reads and what it writes are
    separate buffers that swap roles, so paths never disturb each other. After a step call `adopt`."""

    def __init__(self, K: int, T: int, max_len: int, device="cuda"):
        self.K, self.T, self.max_len, self.device = K, T, max_len, device
        na, ng, i32 = NL // 4, NL - NL // 4, dict(device=device, dtype=torch.int32)
        self.k = torch.zeros(na, K + 1, NKV, max_len, HD, device=device, dtype=BF16)
        self.v = torch.zeros_like(self.k)
        self.ssm, self.scale = gdn_state(ng, 2, False, device)
        self.hist = torch.zeros(ng, 2 * K, 3 + T, QKV, device=device, dtype=BF16)
        self.ring = Ring(ng, 2 * K, T, 1, device)
        self.ring.base, self.ring.pend, self.ring.n_acc = (torch.zeros(1, **i32) for _ in range(3))
        self.n_acc, self.pos = self.ring.n_acc, torch.zeros(1, **i32)
        self.win, self.side, self.s_side = (torch.zeros(1, **i32) for _ in range(3))
        self.off, self.zero = torch.arange(T, **i32), torch.zeros(max(K, T), **i32)
        self.sloc = None
        self.where = (max_len, None)                                       # one region per slot (kernels.cu, Where)

    def reset(self) -> None:
        for t in (self.ssm, self.hist, self.pos, self.n_acc, self.ring.pend, self.win):
            t.zero_()

    def past(self, u: torch.Tensor, slot: int, n: int) -> torch.Tensor:
        """The first n positions of one layer's K or V [heads, n, dim]."""
        return u[slot, :, :n]

    def rewind(self) -> None:
        """Point every buffer at slot 0, where a prompt pass (batch.Prefiller) writes."""
        for t in (self.win, self.side, self.s_side):
            t.zero_()

    def route(self, B: int, T: int):
        """-> slot of the counters, row slots, then the kernels' Route: (rd, wr), (s_rd, s_wr), ctx."""
        b = torch.arange(B, device=self.device, dtype=torch.int32)
        rd, wr = (self.win + self.K * self.side).expand(B).contiguous(), b + self.K * (1 - self.side)
        s_rd, s_wr = self.s_side.expand(B).contiguous(), torch.where(b == 0, 1 - self.s_side, -1)
        return self.zero[:B], (1 + b).repeat_interleave(T).contiguous(), (rd, wr), (s_rd, s_wr), self.zero[:B]

    def end(self) -> None:
        self.side.copy_(1 - self.side)
        self.s_side.copy_(torch.where(self.ring.pend >= self.ring.lim, 1 - self.s_side, self.s_side))
        self.ring.end()

    def adopt(self, win: torch.Tensor, n: torch.Tensor, T: int) -> None:
        """Keep the first n [1] of the T tokens on path win [1]."""
        self.win.copy_(win)
        self.n_acc.copy_(n)
        p, w = (self.pos + self.off[:T]).long(), (1 + win.long()).expand(T)
        for t in (self.k, self.v):
            t[:, torch.zeros_like(p), :, p] = t[:, w, :, p]


class Model:
    def __init__(self, path: str | Path, device="cuda"):
        from safetensors import safe_open
        path = Path(path)
        index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        files = {f: safe_open(path / f, "pt", device=str(device)) for f in set(index.values())}
        pre = "model.language_model."

        def t(name: str) -> torch.Tensor:
            return files[index[name]].get_tensor(name)

        def fp8(*names: str) -> Fp8Linear:
            return Fp8Linear([(t(n + ".weight"), t(n + ".input_scale").item(), t(n + ".weight_scale").item())
                              for n in names])

        def fp4(*names: str) -> Fp4Linear:
            return (GluLinear if len(names) > 1 else Fp4Linear)([(t(n + ".weight"), t(n + ".weight_scale"), t(n + ".input_scale").item(),
                               t(n + ".weight_scale_2").item()) for n in names])

        self.device = torch.device(device)
        self.embed = t(pre + "embed_tokens.weight")
        self.norm = t(pre + "norm.weight")
        self.lm_head = fp4("lm_head")
        self.layers: list[Layer] = []
        for i in range(NL):
            p = f"{pre}layers.{i}."
            m = p + "mlp."
            kw = dict(ln1=t(p + "input_layernorm.weight"), ln2=t(p + "post_attention_layernorm.weight"),
                      gate_up=fp4(m + "gate_proj", m + "up_proj"), down=fp4(m + "down_proj"))
            if is_attn(i):
                a = p + "self_attn."
                kw.update(inp=fp8(a + "q_proj", a + "k_proj", a + "v_proj"), out=fp8(a + "o_proj"),
                          q_norm=t(a + "q_norm.weight"), k_norm=t(a + "k_norm.weight"))
            else:
                g = p + "linear_attn."
                kw.update(inp=fp8(g + "in_proj_qkv", g + "in_proj_z"), out=fp8(g + "out_proj"),
                          w_ba=torch.cat([t(g + "in_proj_b.weight"), t(g + "in_proj_a.weight")]).t().contiguous(),
                          conv_w=t(g + "conv1d.weight").squeeze(1).contiguous(),
                          conv_b=torch.zeros(QKV, device=device, dtype=BF16),
                          a_log=t(g + "A_log").float(), dt_bias=t(g + "dt_bias"), g_norm=t(g + "norm.weight"))
            self.layers.append(Layer(**kw))
        self.inv_freq = 1.0 / (1e7 ** (torch.arange(0, ROT, 2, device=device, dtype=F32) / ROT))

    # ---- pieces
    @staticmethod
    def _rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w.float())).to(x.dtype)

    def _attn(self, l: Layer, ai: int, x: torch.Tensor, c: Cache, cos, sin, mask, span: int) -> torch.Tensor:
        B = x.shape[0]
        y = l.inp(x)
        qg, k, v = y.split([2 * NQ * HD, NKV * HD, NKV * HD], dim=-1)
        # The gate is interleaved per head: each head's 512 outputs are 256 query dims then 256 gate dims.
        q, gate = qg.reshape(B, NQ, 2 * HD).split(HD, dim=-1)
        q, k = self._rms(q, l.q_norm), self._rms(k.reshape(B, NKV, HD), l.k_norm)

        def rot(u):
            r, rest = u[..., :ROT], u[..., ROT:]
            a, b = r.chunk(2, dim=-1)
            return torch.cat([r * cos + torch.cat([-b, a], dim=-1) * sin, rest], dim=-1)

        q, k = rot(q), rot(k)
        K, V = c.k[ai], c.v[ai]
        idx = c.pos.long().view(B, 1, 1, 1).expand(B, NKV, 1, HD)
        K.scatter_(2, idx, k.unsqueeze(2))
        V.scatter_(2, idx, v.reshape(B, NKV, 1, HD))
        o = F.scaled_dot_product_attention(q.reshape(B, NKV, NQ // NKV, HD), K[:, :, :span], V[:, :, :span],
                                           attn_mask=mask)
        return l.out((o.reshape(B, NQ, HD) * torch.sigmoid(gate)).reshape(B, NQ * HD))

    def _gdn(self, l: Layer, gi: int, x: torch.Tensor, c: Cache) -> torch.Tensor:
        import flashinfer
        B = x.shape[0]
        y = l.inp(x)
        # Contiguous copies: the fused kernel takes packed [B, 10240] rows.
        o, _, _ = flashinfer.gdn_fused_decode_step(x, l.w_ba, y[:, :QKV].contiguous(), l.conv_w, l.conv_b,
                                                   c.conv[gi].transpose(-1, -2), l.a_log, l.dt_bias, None, c.ssm[gi],
                                                   c.slots, True, None)
        o = o.reshape(B, GV, GD).float()
        z = y[:, QKV:].reshape(B, GV, GD)
        o = (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS)).to(BF16) * l.g_norm
        o = (o.float() * F.silu(z.float())).to(BF16)
        return l.out(o.reshape(B, GV * GD))

    # ---- one token per sequence, fused kernels (kernels.cu); same arithmetic as `step`
    def step_fused(self, tokens: torch.Tensor, c: Cache) -> torch.Tensor:
        """tokens [B] at positions c.pos -> logits [B, VOCAB]. Handles any context length up to c.max_len."""
        import flashinfer

        M = tokens.shape[0]

        def new(*shape, dtype=torch.uint8):
            return torch.empty(*shape, device=self.device, dtype=dtype)

        x, h = F.embedding(tokens, self.embed), None
        q_in, hid = new(M, H, dtype=FP8), new(M, H, dtype=BF16)
        q_out, qh = new(M, GV * GD, dtype=FP8), new(M, NQ * HD, dtype=BF16)
        q4, s4 = new(M, H // 2), new(128, H // 16)          # block scales pad to a 128-row tile
        d4, ds4 = new(M, FFN // 2), new(128, FFN // 16)
        ai = gi = 0
        for i, l in enumerate(self.layers):
            attn = is_attn(i)
            call("add_norm_q8", M, h, x, l.ln1, 1.0, l.inp.inv, q_in, None if attn else hid)
            y = l.inp.mm(q_in)
            if attn:
                call("attn", M, y, l.inp.ratio(1), l.inp.ratio(2), l.q_norm, l.k_norm, c.pos, c.slots, qh, c.k[ai],
                     c.v[ai], c.max_len, None, l.out.inv, q_out)
                ai += 1
            else:
                o, _, _ = flashinfer.gdn_fused_decode_step(
                    hid, l.w_ba, y[:, :QKV].contiguous(), l.conv_w, l.conv_b, c.conv[gi].transpose(-1, -2), l.a_log,
                    l.dt_bias, None, c.ssm[gi], c.slots, True, None)
                call("gdn_post", M, o, y, l.inp.ratio(1), l.g_norm, l.out.inv, q_out)
                gi += 1
            h = l.out.mm(q_out)
            call("add_norm_q4", M, h, x, l.ln2, l.gate_up.inv, q4, s4)
            l.gate_up.glu(q4, s4, l.down.inv, d4, ds4)
            h = l.down.mm(d4, ds4)
        call("add_norm_q4", M, h, x, self.norm, self.lm_head.inv, q4, s4)
        c.pos += 1
        return self.lm_head.mm(q4, s4)

    # ---- T tokens per sequence (speculative verify, chunked prefill, or plain batched decode at T = 1)
    def verify(self, tokens: torch.Tensor, c: SpecCache | TreeCache, aux_layers: tuple[int, ...] = (), aux: list | None = None,
               splits: int = 16):
        """tokens [B, T] following the accepted prefix -> logits [B * T, VOCAB]. Commits the previous step first. B counts
        sequences (SpecCache) or draft paths of one sequence (TreeCache).
        The outputs of `aux_layers` are appended to `aux` (drafter context). `splits`: see ops.attn_scratch."""
        from .sample import UNIFORM
        B, T = tokens.shape
        M = B * T

        def new(*shape, dtype=torch.uint8):
            return torch.empty(*shape, device=self.device, dtype=dtype)

        r = c.ring
        c.pos += c.n_acc
        r.begin()
        seqs, slots, via, s_via, ctx = c.route(B, T)
        row_pos = (c.pos[:, None] + c.off[:T]).expand(B, T).reshape(-1).contiguous()
        x, h = F.embedding(tokens.reshape(-1), self.embed), None
        q_in, hid = new(M, H, dtype=FP8), new(M, H, dtype=BF16)
        q_out, qh = new(M, GV * GD, dtype=FP8), new(M, NQ * HD, dtype=BF16)
        qn, val, o = new(M, GK * GD, dtype=F32), new(M, GV * GD, dtype=BF16), new(M, GV * GD, dtype=BF16)
        kn, gram = new(M, GK * GD, dtype=F32), new(B, GK, 16, 16, 2, dtype=F32)
        pad = (M + 127) // 128 * 128
        q4, s4 = new(M, H // 2), new(pad, H // 16)
        d4, ds4 = new(M, FFN // 2), new(pad, FFN // 16)
        splits, acc, ts = attn_scratch(B, T, NQ, NKV, HD, self.device, splits)
        ai = gi = 0
        for i, l in enumerate(self.layers):
            attn = is_attn(i)
            call("add_norm_q8", M, h, x, l.ln1, 1.0, l.inp.inv, q_in, None if attn else hid)
            if i - 1 in aux_layers:                             # x now includes layer i - 1's MLP output
                aux.append(x.clone())
            y = l.inp.mm(q_in)
            if attn:
                call("attn_rows", B, T, y, l.inp.ratio(1), l.inp.ratio(2), l.q_norm, l.k_norm, row_pos, slots,
                     qh, c.k[ai], c.v[ai], c.max_len, None, splits, acc, ts, l.out.inv, q_out, M, *UNIFORM, ctx)
                ai += 1
            else:
                call("gdn_conv", B, T, r.R, c.hist.shape[2], y, y.shape[1], hid @ l.w_ba, l.conv_w, l.a_log, l.dt_bias,
                     seqs, r.n_acc, r.base, r.pend, c.hist[gi], qn, kn, r.kn[gi], val, r.gate[gi], None, None, *via)
                call("gdn_rule", B, T, r.R, r.lim, c.ssm[gi], seqs, r.base, r.pend, qn, kn, gram, r.kn[gi], val,
                     r.gate[gi], r.delta[gi], o, None, None, *via, *s_via, None if c.scale is None else c.scale[gi])
                call("gdn_post", M, o, y, l.inp.ratio(1), l.g_norm, l.out.inv, q_out)
                gi += 1
            h = l.out.mm(q_out)
            call("add_norm_q4", M, h, x, l.ln2, l.gate_up.inv, q4, s4)
            l.gate_up.glu(q4, s4, l.down.inv, d4, ds4)
            h = l.down.mm(d4, ds4)
        c.end()
        call("add_norm_q4", M, h, x, self.norm, self.lm_head.inv, q4, s4)
        return self.lm_head.mm(q4, s4)

    # ---- one token per sequence, plain PyTorch glue: the reference for step_fused
    # rows a prompt pass or a step may ask of a product
    WARM = sorted({n for k in range(13) for n in (2 ** k, 2 ** k + 1, 3 * 2 ** k // 2)} | {8192})

    def warm(self) -> dict:
        """Run every kind of product at every size once: FlashInfer compiles its kernels, and cuBLAS loads its own, when a size first comes up, and
        a server must not stop for up to a second then. -> {(product, rows): seconds} of the slow ones"""
        import time
        slow = {}
        for name, lin in (("gdn_in", self.layers[0].inp), ("gdn_out", self.layers[0].out), ("attn_in", self.layers[3].inp), ("attn_out", self.layers[3].out),
                          ("gate_up", self.layers[0].gate_up), ("down", self.layers[0].down), ("lm_head", self.lm_head)):
            fp4 = isinstance(lin, Fp4Linear)
            for M in self.WARM:
                t0 = time.perf_counter()
                q = torch.zeros(M, lin.w.shape[1], device=self.device, dtype=torch.uint8 if fp4 else FP8)
                if not fp4:
                    lin.mm(q)
                elif not (isinstance(lin, GluLinear) and M >= lin.FUSED):
                    lin.mm(q, torch.zeros((M + 127) // 128 * 128, q.shape[1] // 8, device=self.device, dtype=torch.uint8))
                if time.perf_counter() - t0 > 0.05:
                    slow[f"{name} {M}"] = round(time.perf_counter() - t0, 2)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return slow

    def step(self, tokens: torch.Tensor, c: Cache, span: int) -> torch.Tensor:
        """tokens [B] at positions c.pos -> logits [B, VOCAB]. Attention reads the first `span` cache positions."""
        x = F.embedding(tokens, self.embed)
        ang = c.pos.float()[:, None] * self.inv_freq
        cos, sin = (torch.cat([f, f], dim=-1).to(BF16)[:, None] for f in (ang.cos(), ang.sin()))
        mask = (torch.arange(span, device=x.device)[None] <= c.pos[:, None])[:, None, None]
        ai = gi = 0
        for i, l in enumerate(self.layers):
            h = self._rms(x, l.ln1)
            if is_attn(i):
                h = self._attn(l, ai, h, c, cos, sin, mask, span)
                ai += 1
            else:
                h = self._gdn(l, gi, h, c)
                gi += 1
            x = x + h
            y = l.gate_up(self._rms(x, l.ln2))
            x = x + l.down(F.silu(y[:, :FFN]) * y[:, FFN:])
        c.pos += 1
        return self.lm_head(self._rms(x, self.norm))
