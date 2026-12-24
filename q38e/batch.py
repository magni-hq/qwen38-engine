"""Batched serving, greedy or sampled per request: continuous batching over fixed sequence slots.

Decode is one CUDA graph per batch-size bucket; rows map to slots through a GPU index, so finished sequences leave holes
without moving any state. Sampled tokens stay on the GPU, so the next step is queued before the host has read the last.
Prefill packs several prompts into passes of up to ROWS tokens and runs eagerly.
"""
from __future__ import annotations

import itertools
import threading
import time
from collections import Counter, deque

import torch
import torch.nn.functional as F

from .model import BF16, CONV_W, F32, FFN, FP8, GD, GK, GV, H, HD, NKV, NL, NQ, QKV, Model, Ring, gdn_state, is_attn
from .ops import attn_scratch, call
from .sample import GREEDY, UNIFORM, Sampling, SamplingSlots, allot, paths

ROWS, BLK = 4608, 16                                                       # rows per prefill pass; GDN block (kernels.cu)
LONE = 32768                                                               # rows of a pass that holds one long prompt
PAGE = 64                                                                  # positions per K/V page (kernels.cu)


class Saved:
    """A prompt prefix that later prompts can start from: its K/V pages (the last one a private copy if the prefix ends inside it) and, in
    store slot `at`, the recurrent state and history after its last token. That state cannot be rewound, so a prefix is of use only whole."""

    def __init__(self, ids: list[int], pages: list[int], at: int):
        self.ids, self.pages, self.at = ids, pages, at


class PagePool:
    """Hands out pages of K/V, so a sequence takes the memory its length needs. `table` [slots + 1, pages of max_len] names them on
    the GPU; page 0 is scratch: whatever lies past a sequence's reservation, and the padding slot, points at it. The last `paths` rows
    belong to draft paths, whose few rows per step all go to one page of their own."""

    def __init__(self, slots: int, max_len: int, positions: int, paths: int = 0, device="cuda"):
        self.width, shared = -(-max_len // PAGE), -(-positions // PAGE) + 1
        if self.width >= shared:
            raise ValueError(f"{positions} positions cannot hold one sequence of {max_len}")
        self.count = shared + paths
        self.table = torch.zeros(slots + 1 + paths, self.width, device=device, dtype=torch.int32)
        for i in range(paths):
            self.table[slots + 1 + i] = shared + i
        self.where, self.max_len = (self.width, self.table), max_len
        self.free, self.held = list(range(1, shared))[::-1], {}
        self.refs: Counter = Counter()                                      # holders of a page: one sequence, and saved prefixes
        self.saved: list[Saved] = []                                        # least recently used first

    def need(self, n: int) -> int:
        return -(-min(n, self.max_len) // PAGE)

    def room(self, k: int, keep: Saved | None = None) -> bool:
        """Whether k pages are free, after dropping saved prefixes (not `keep`) if that helps."""
        for p in list(self.saved):
            if k <= len(self.free):
                break
            if p is not keep:
                self.saved.remove(p)
                self.drop(p.pages)
        return k <= len(self.free)

    def take(self, k: int) -> list[int]:
        if not self.room(k):
            raise RuntimeError(f"{k} pages wanted, {len(self.free)} free")
        new = [self.free.pop() for _ in range(k)]
        self.refs.update(new)
        return new

    def drop(self, pages: list[int]) -> None:
        for p in pages:
            self.refs[p] -= 1
            if not self.refs[p]:
                self.free.append(p)

    def reserve(self, slot: int, n: int, shared: list[int] | None = None) -> None:
        """Room for n positions, the first ones in pages `shared` with a saved prefix. The table changes in stream order, after every
        step already queued."""
        self.release(slot)
        shared = shared or []
        self.refs.update(shared)                                            # first, so that making room cannot drop them
        k = self.need(n)
        self.held[slot] = shared + self.take(k - len(shared))
        row = torch.tensor(self.held[slot] + [0] * (self.width - k), dtype=torch.int32, pin_memory=True)
        self.table[slot].copy_(row, non_blocking=True)

    def extend(self, slot: int, k: int) -> None:
        """k more pages at the end of what the slot holds."""
        a = len(self.held[slot])
        new = self.take(k)
        self.held[slot] += new
        self.table[slot, a:a + k].copy_(torch.tensor(new, dtype=torch.int32, pin_memory=True), non_blocking=True)

    def release(self, slot: int) -> None:
        self.drop(self.held.pop(slot, []))

    def past(self, u: torch.Tensor, slot: int, n: int) -> torch.Tensor:
        """The first n positions of one layer's K or V [heads, n, dim]."""
        x = u[self.table[slot, :-(-n // PAGE)].long()]
        return x.transpose(0, 1).reshape(NKV, -1, HD)[:, :n]


def flash(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Causal attention on the tensor cores for the last n of L positions: q [n, NQ * HD], k and v [NKV, L, HD] -> [n, NQ, HD].
    The operator itself aligns the causal mask to the last key, which F.scaled_dot_product_attention does not offer. Query heads
    that share a K/V head are the heads of one batch entry, all reading the same memory (head stride 0)."""
    n, g = q.shape[0], NQ // NKV
    q = q.view(n, NKV, g, HD).permute(1, 2, 0, 3)
    k, v = (u[:, None].expand(-1, g, -1, -1) for u in (k, v))
    return torch._scaled_dot_product_flash_attention(q, k, v, 0.0, True)[0].permute(2, 0, 1, 3).reshape(n, NQ, HD)


class Slots:
    """Device state for `n` sequences plus one scratch slot (index n) that pads partly filled batches."""

    def __init__(self, n: int, max_len: int, J: int, pool: PagePool, device="cuda"):
        self.n, self.max_len, self.J = n, max_len, J
        self.where, self.past, self.sloc = pool.where, pool.past, None
        na, ng, s = NL // 4, NL - NL // 4, n + 1
        f = dict(device=device, dtype=F32)
        self.k = torch.zeros(na, pool.count, NKV, PAGE, HD, device=device, dtype=BF16)
        self.v = torch.zeros_like(self.k)
        self.ssm, self.scale = torch.zeros(ng, s, GV, GD, GD, **f), None
        self.hist = torch.zeros(ng, s, CONV_W - 1, QKV, device=device, dtype=BF16)
        self.jk, self.jg = torch.zeros(ng, s, 2 * J, GK * GD, **f), torch.zeros(ng, s, 2 * J, GV, 2, **f)
        self.jd = torch.zeros(ng, s, 2 * J, GV * GD, **f)
        self.pos = torch.zeros(s, device=device, dtype=torch.int32)        # next position to run
        self.cnt = torch.zeros(s, device=device, dtype=torch.int32)        # journal counter, see kernels.cu
        self.cur = torch.zeros(s, device=device, dtype=torch.int64)        # next input token
        self.samp = SamplingSlots(s)


class Prefiller:
    """The decoder stack over packed rows, and prompt passes that leave a sequence ready for its next step. `s` holds the
    state: Slots, SpecSlots, or one sequence's TreeCache. A prompt of up to `rows` tokens runs in one pass; a longer one is
    split, and its later parts use a slower attention kernel."""

    def __init__(self, model: Model, state, rows: int = ROWS):
        self.m, self.s, self.pass_rows, self.lone_rows = model, state, rows, max(rows, LONE)

    def _new(self, *shape, dtype=torch.uint8):
        return torch.empty(*shape, device="cuda", dtype=dtype)

    def _layers(self, tokens, row_pos, row_slot, gdn, whole=None, aux=None, T=0, B=0, lay=UNIFORM, keep=None, ctx=None):
        """The decoder stack over M rows -> (last MLP output, residual). `gdn(gi, layer, y, hid, out)` runs the recurrence.
        `whole`: [(first row, rows, slot, position of the first row)] when the rows are stretches of prompts.
        `aux`: {layer index: None}, filled with those layers' outputs (drafter context).
        `T`: rows come as T consecutive positions per sequence (0: any mix, as in split prefills), or up to T for each of B
        sequences as `lay` says.
        `ctx`: the K/V slots of everything before each of B draft paths' own rows.
        `keep`: the rows whose output is wanted (default all); the last layer only finishes those."""
        m, s, M = self.m, self.s, tokens.shape[0]
        new, pad = self._new, (M + 127) // 128 * 128
        x, h = F.embedding(tokens, m.embed), None
        q_in, hid, q_out, qh = new(M, H, dtype=FP8), new(M, H, dtype=BF16), new(M, GV * GD, dtype=FP8), new(M, NQ * HD, dtype=BF16)
        q4, s4, d4, ds4 = new(M, H // 2), new(pad, H // 16), new(M, FFN // 2), new(pad, FFN // 16)
        o = new(M, GV * GD, dtype=BF16)
        if T:
            B = B or M // T
            splits, acc, ts = attn_scratch(B, T, NQ, NKV, HD, "cuda")
        ai = gi = 0
        for i, l in enumerate(m.layers):
            attn = is_attn(i)
            call("add_norm_q8", M, h, x, l.ln1, 1.0, l.inp.inv, q_in, None if attn else hid)
            if aux and i - 1 in aux:
                aux[i - 1] = x.clone()
            y = l.inp.mm(q_in)
            if keep is not None and i == NL - 1:                           # every row leaves its K/V, the kept ones go on
                call("attn_prep", M, y, l.inp.ratio(1), l.inp.ratio(2), l.q_norm, l.k_norm, row_pos, row_slot, qh, s.k[ai],
                     s.v[ai], *s.where)
                M = len(keep)
                if not M:
                    return None, None
                y, x, row_pos, row_slot, pad = y[keep], x[keep], row_pos[keep], row_slot[keep], (M + 127) // 128 * 128
                q_out, q4, s4, d4, ds4 = q_out[:M], q4[:M], s4[:pad], d4[:M], ds4[:pad]
                whole = None
            if attn and whole:
                call("attn_prep", M, y, l.inp.ratio(1), l.inp.ratio(2), l.q_norm, l.k_norm, row_pos, row_slot, qh, s.k[ai],
                     s.v[ai], *s.where)
                if self.paged:                                             # every prompt in one call, straight from the pages
                    o = self.paged.run(qh.view(M, NQ, HD), (s.k[ai], s.v[ai]))
                else:
                    o = torch.cat([flash(qh[a:a + n], s.past(s.k[ai], sl, p0 + n), s.past(s.v[ai], sl, p0 + n)) for a, n, sl, p0 in whole])
                call("attn_gate", M, o.contiguous(), y, l.out.inv, q_out)
                ai += 1
            elif attn and T:
                call("attn_rows", B, T, y, l.inp.ratio(1), l.inp.ratio(2), l.q_norm, l.k_norm, row_pos, row_slot, qh,
                     s.k[ai], s.v[ai], *s.where, splits, acc, ts, l.out.inv, q_out, M, *lay, ctx)
                ai += 1
            elif attn:
                call("attn_many" if M > 16 else "attn", M, y, l.inp.ratio(1), l.inp.ratio(2), l.q_norm, l.k_norm, row_pos,
                     row_slot, qh, s.k[ai], s.v[ai], *s.where, l.out.inv, q_out)
                ai += 1
            else:
                gdn(gi, l, y, hid, o)
                call("gdn_post", M, o, y, l.inp.ratio(1), l.g_norm, l.out.inv, q_out)
                gi += 1
            h = l.out.mm(q_out)
            call("add_norm_q4", M, h, x, l.ln2, l.gate_up.inv, q4, s4)
            l.gate_up.glu(q4, s4, l.down.inv, d4, ds4)
            h = l.down.mm(d4, ds4)
        return h, x

    def _head(self, h, x, pos, slot, draft=None, T=0, lay=UNIFORM):
        """Final norm, LM head and token choice for rows at input positions `pos` of `slot`."""
        M = x.shape[0]
        q4, s4 = self._new(M, H // 2), self._new((M + 127) // 128 * 128, H // 16)
        call("add_norm_q4", M, h, x, self.m.norm, self.m.lm_head.inv, q4, s4)
        return self.s.samp.pick(self.m.lm_head.mm(q4, s4), pos, slot, draft, T, lay)

    def prefill(self, jobs: list[tuple[list[int], int]], sampling: list[Sampling] | None = None) -> torch.Tensor:
        """jobs: (prompt ids, slot), at most one per slot -> each prompt's first new token (device tensor). `sampling` holds
        for the rest of each sequence (default greedy)."""
        done = [0] * len(jobs)
        self.start(jobs, sampling)
        first = self._new(len(jobs), dtype=torch.int64)
        while any(d < len(j[0]) for d, j in zip(done, jobs)):
            room, parts = self.pass_rows, []                                         # (job, from, to)
            for q, (ids, _) in enumerate(jobs):
                n = len(ids) - done[q]
                if 0 < n <= room or (n > 0 and not parts):                     # split only prompts longer than a pass
                    n = min(n, room if parts else max(room, self.lone_rows))   # a long prompt gets a pass of its own
                    parts.append((q, done[q], done[q] + n))
                    room -= n
            self._prefill_pass(jobs, parts, first)
            for q, _, e in parts:
                done[q] = e
        return first

    def start(self, jobs, sampling: list[Sampling] | None = None) -> None:
        """Ready the slots of new sequences for their first `fill`."""
        self._room([slot for _, slot in jobs])
        self.s.samp.set([j[1] for j in jobs], sampling or [GREEDY] * len(jobs))
        for _, slot in jobs:
            self.s.hist[:, slot].zero_()

    def fill(self, jobs, parts, snaps=()) -> torch.Tensor:
        """One pass over parts [(job, from, to)] -> first new tokens [jobs], set for the jobs whose prompt ends here. snaps [(part, position,
        store index)]: also keep the recurrent state and history after `position` there (see `keep`)."""
        first = self._new(len(jobs), dtype=torch.int64)
        self._prefill_pass(jobs, parts, first, snaps)
        return first

    def _prefill_pass(self, jobs, parts, first, snaps=()) -> None:
        s = self.s
        lens = [e - a for _, a, e in parts]
        starts = [sum(lens[:i]) for i in range(len(lens))]
        M, Q = sum(lens), len(parts)

        def dev(x, dtype=torch.int32):
            return torch.tensor(x, dtype=dtype, pin_memory=True).to("cuda", non_blocking=True)
        toks = dev([t for q, a, e in parts for t in jobs[q][0][a:e]], torch.int64)
        pos = dev([p for _, a, e in parts for p in range(a, e)])
        rel = dev([p for n in lens for p in range(n)])
        rslot = dev([jobs[q][1] for (q, _, _), n in zip(parts, lens) for _ in range(n)])
        start, length, slot = dev(starts), dev(lens), dev([jobs[q][1] for q, _, _ in parts])
        fresh = dev([int(a == 0) for _, a, _ in parts])
        cut = {}                                                           # blocks also end where a state is kept
        for i, p, at in snaps:
            cut.setdefault(i, {})[p - parts[i][1]] = s.store + at
        blocks, nb = [], []
        for i, (st, n) in enumerate(zip(starts, lens)):
            ends = sorted(set(range(BLK, n, BLK)) | set(cut.get(i, {})) | {n})
            blocks += [(st + a, e - a, cut.get(i, {}).get(e, -1)) for a, e in zip([0] + ends[:-1], ends)]
            nb.append(len(ends))
        blk0, blk_row, blk_len = dev([sum(nb[:i]) for i in range(Q + 1)]), dev([x[0] for x in blocks]), dev([x[1] for x in blocks])
        snap = dev([x[2] for x in blocks]) if snaps else None
        keep_rows = [(at, starts[i] + p - parts[i][1]) for i, p, at in snaps]
        gram, solve = self._new(len(blocks), GK, BLK, BLK, 2, dtype=F32), self._new(len(blocks), GV, 33, BLK, dtype=F32)
        whole = [(st, n, jobs[q][1], a) for st, n, (q, a, _) in zip(starts, lens, parts)]
        self.paged = self._plan(lens, [(jobs[q][1], e) for q, _, e in parts])
        qn, kn = self._new(M, GK * GD, dtype=F32), self._new(M, GK * GD, dtype=F32)
        gate, v = self._new(M, GV, 2, dtype=F32), self._new(M, GV * GD, dtype=BF16)
        sl = slot.long()
        home = slot if s.sloc is None else s.sloc[sl].contiguous()                     # where the recurrent state is
        tail = (length.long()[:, None] + torch.arange(-3, 0, device="cuda"))            # last 3 tokens of each chunk
        src, old = (start.long()[:, None] + tail).clamp_min(0), (tail + 3).clamp_max(2)
        mix = min(lens) < 3                                                            # some come from the old history

        def gdn(gi, l, y, hid, o):
            call("gdn_prefill", M, Q, len(blocks), y, y.shape[1], hid @ l.w_ba, l.conv_w, l.a_log, l.dt_bias, rel, rslot,
                 start, length, blk0, blk_row, blk_len, home, fresh, s.hist[gi], s.hist.shape[2], s.ssm[gi], qn, kn, gram, gate, v, o,
                 None if s.scale is None else s.scale[gi], solve, snap)
            for at, e in keep_rows:                                        # the history after a kept prefix: its last 3 rows
                s.store_hist[gi, at] = y[e - (CONV_W - 1):e, :QKV]
            new = y[src, :QKV]
            if mix:
                new = torch.where(tail[..., None] >= 0, new, s.hist[gi][sl[:, None], old])
            s.hist[gi][:, :CONV_W - 1].index_copy_(0, sl, new)
        aux = self._aux()
        ends = [i for i, (q, _, e) in enumerate(parts) if e == len(jobs[q][0])]        # prompts finished in this pass
        last = dev([starts[i] + lens[i] - 1 for i in ends], torch.int64)
        h, x = self._layers(toks, pos, rslot, gdn, whole, aux, keep=last)
        if ends:
            top = self._head(h, x, pos[last], rslot[last])
            es = dev([jobs[parts[i][0]][1] for i in ends], torch.int64)
            s.cur.index_copy_(0, es, top)
            s.pos.index_copy_(0, es, dev([len(jobs[parts[i][0]][0]) for i in ends]))
            self._restart(es)
            first.index_copy_(0, dev([parts[i][0] for i in ends], torch.int64), top)
            self.ready = torch.empty(first.shape, dtype=torch.int64, pin_memory=True).copy_(first, non_blocking=True), torch.cuda.Event()
            self.ready[1].record()                                         # the first tokens, before the drafters' context
        self._context(aux, pos, rslot)


    paged = None

    def _plan(self, lens, ends):
        """FlashInfer's paged prefill attention for this pass (prompt i: lens[i] queries at the end of ends[i] = (slot, positions)), or None
        when the state has no page pool (single stream, one prompt per pass)."""
        pool = getattr(self, "pool", None)
        if pool is None:
            return None
        import flashinfer
        if getattr(self, "_fi", None) is None:
            self._fi = flashinfer.BatchPrefillWithPagedKVCacheWrapper(torch.empty(256 << 20, dtype=torch.uint8, device="cuda"), kv_layout="HND")
        pages = [pool.held[sl][:-(-e // PAGE)] for sl, e in ends]

        def dev(x):                                                         # plan() reads these on the host
            return torch.tensor(x, dtype=torch.int32)
        qo = dev([0] + list(itertools.accumulate(lens)))
        kv = dev([0] + list(itertools.accumulate(len(p) for p in pages)))
        self._fi.plan(qo, kv, dev([x for p in pages for x in p]), dev([e - (len(p) - 1) * PAGE for p, (_, e) in zip(pages, ends)]),
                      NQ, NKV, HD, PAGE, causal=True, q_data_type=BF16, kv_data_type=BF16)
        return self._fi

    def _room(self, slots: list[int]) -> None:
        """Make sure the slots have memory for a whole sequence."""

    # hooks for engines with drafters
    def _aux(self):
        return None

    def _context(self, aux, pos, slot) -> None:
        pass

    def _restart(self, slots) -> None:
        self.s.cnt.index_fill_(0, slots, 0)


class Batcher(Prefiller):
    MARGIN = 2                                                              # positions a late stop can overrun
    prefixes = 0                                                            # prompt prefixes kept for later prompts (SpecBatcher)
    n_paths = 0                                                             # most draft paths in a step that verifies several per sequence

    def __init__(self, model: Model, slots: int, max_len: int, J: int = 8, buckets=(1, 4, 8, 16, 32, 64, 96, 128, 192, 256),
                 positions: int = 0):
        """`positions`: K/V memory shared by all sequences, in tokens (default: max_len for every slot)."""
        self.warmed = model.warm()
        self.pool = PagePool(slots, max_len, positions or slots * max_len, self.n_paths)
        super().__init__(model, self._slots(slots, max_len, J))
        self.buckets = sorted({min(b, slots) for b in buckets})
        self.rows = {b: torch.full((b,), slots, device="cuda", dtype=torch.int32) for b in self.buckets}
        self.graphs, pool = {}, None
        self.prefill([(list(range(1000, 1040)), 0)])
        for b in reversed(self.buckets):                                   # largest first, so the pool is shared
            self._decode(self.rows[b])
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                top = self._decode(self.rows[b])
            pool = pool or g.pool()
            self.graphs[b] = (g, top)
        self.graph_pool = pool
        self.pool.release(0)

    def _slots(self, n, max_len, J):
        return Slots(n, max_len, J, self.pool)

    def _room(self, slots) -> None:
        for slot in slots:                                                  # the scheduler has reserved less than this already
            if slot not in self.pool.held:
                self.pool.reserve(slot, self.s.max_len)

    def _decode(self, rows):
        s, B = self.s, rows.shape[0]
        idx = rows.long()
        qn, v = self._new(B, GK * GD, dtype=F32), self._new(B, GV * GD, dtype=BF16)

        def gdn(gi, l, y, hid, o):
            call("gdn_conv1", B, y, y.shape[1], hid @ l.w_ba, l.conv_w, l.a_log, l.dt_bias, rows, s.cnt, s.J, s.hist[gi],
                 qn, s.jk[gi], s.jg[gi], v)
            call("gdn_rule1", B, s.ssm[gi], rows, s.cnt, s.J, qn, s.jk[gi], s.jg[gi], v, s.jd[gi], o)
        pos = s.pos[idx].contiguous()
        top = self._head(*self._layers(s.cur[idx], pos, rows, gdn, T=1), pos, rows)
        s.cur.index_copy_(0, idx, top)
        s.pos.index_copy_(0, idx, pos + 1)
        c = s.cnt[idx] + 1
        s.cnt.index_copy_(0, idx, torch.where(c > 2 * s.J, 1, c).int())
        s.pos[-1:].zero_()                                                 # the padding slot never advances
        return top


class SpecSlots:
    """Like Slots, for T-token verify steps: accepted tokens wait in a ring journal and are committed in bulk."""

    def __init__(self, n: int, max_len: int, T: int, lim: int, half: bool, pool: PagePool, seqs: int, paths: int, store: int, device="cuda"):
        """Steps with several draft paths serve up to `seqs` sequences and `paths` paths. A path writes its history and journal to a
        slot of its own (n + 1 ...) and the winner's are copied back; the recurrent state is written beside the one being read, to a
        spare slot that then changes places with it (`sloc`: where each sequence's state is). `store`: saved prefixes."""
        self.n, self.max_len, self.T = n, max_len, T
        self.where, self.past, self.sloc = pool.where, pool.past, None
        na, ng, s = NL // 4, NL - NL // 4, n + 1
        f = dict(device=device, dtype=F32)
        self.k = torch.zeros(na, pool.count, NKV, PAGE, HD, device=device, dtype=BF16)
        self.v = torch.zeros_like(self.k)
        self.ssm, self.scale = gdn_state(ng, s + seqs + store, half, device)
        self.store, self.store_hist = s + seqs, torch.zeros(ng, store, CONV_W - 1, QKV, device=device, dtype=BF16)
        self.sloc = torch.arange(s, device=device, dtype=torch.int32)
        self.spare = torch.arange(s, s + seqs, device=device, dtype=torch.int32)
        self.path = torch.arange(s, s + paths, device=device, dtype=torch.int32)
        self.hist = torch.zeros(ng, s + paths, CONV_W - 1 + T, QKV, device=device, dtype=BF16)
        self.ring = Ring(ng, s + paths, T, lim, device)
        self.pos = torch.zeros(s, device=device, dtype=torch.int32)        # tokens accepted when the last step began
        self.n_acc = self.ring.n_acc                                       # tokens that step accepted
        self.cur = torch.zeros(s, device=device, dtype=torch.int64)        # pending token
        self.samp = SamplingSlots(s)


class SpecBatcher(Batcher):
    """Every sequence drafts T - 1 tokens, has some of them checked and accepts its own prefix, all in one graph per batch
    size. Large batches check fewer rows than T per sequence and give them to the drafts most likely to be accepted
    (sample.allot). Steps return [B, T + 1]: the target's tokens, then how many count."""

    LONG = 16                                                               # block length of the long steps

    def __init__(self, model: Model, drafter, slots: int, max_len: int, buckets=(1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256),
                 verify=lambda batch: 4 if batch >= 96 else 6 if batch >= 64 else 8, lim: int = 1, half: bool = True,
                 positions: int = 0, paths=lambda batch: {1: 6, 2: 4, 4: 2}.get(batch, 1),
                 prefixes: int = 0, lean: float = 0, long=lambda batch: {1: 4, 2: 2}.get(batch, 0)):
        """`long`: draft paths per sequence in steps of LONG tokens instead of T, by batch size (0: none), which a Scheduler takes while
        most drafts are accepted. Only for batch sizes with several paths in the short steps too.
        `paths`: draft paths verified per sequence, by batch size; from 8 sequences up a second one costs more than it brings."""
        self.lean, self.leaning, self.lean_graphs = lean, False, {}        # rows per sequence in the steps taken while prompts wait
        self.paths, self.prefixes = paths, prefixes                         # `prefixes`: how many prompt prefixes to keep (75 MB each)
        few = [b for b in {min(b, slots) for b in buckets} if paths(b) > 1]
        self.n_seqs, self.n_paths = max(few, default=0), max((b * paths(b) for b in few), default=0)
        self.half = half                                                   # recurrent state in 16 bits
        self.lim = lim                                                     # accepted tokens to gather before a state write (6: 2% faster from 128 up,
        #                                                                    but a Scheduler with MIX needs every step's written)
        self.d, self.T, self.verify_len = drafter, drafter.T, verify       # verify(batch size) -> average rows per sequence
        longs = [b for b in few if long(b) and long(b) * b <= self.n_paths] if lim == 1 else []        # a step replays at most 16 tokens
        self.reach = self.LONG if longs else self.T                         # most positions a step can add
        self.MARGIN = 2 * self.reach + 2
        self.long_graphs: dict = {}
        self.off = torch.arange(self.T, device="cuda")
        super().__init__(model, slots, max_len, self.T, buckets, positions)
        if longs:
            # history of the long steps: a slot per path, then one per sequence. Everything else fits the short steps' slots, because
            # paths read one slot and write another
            self.long_hist = torch.zeros(NL - NL // 4, self.n_paths + self.n_seqs, CONV_W - 1 + self.LONG, QKV, device="cuda", dtype=BF16)
            self.long_d = drafter.at(self.LONG, 0)
            self.prefill([(list(range(1000, 1040)), 0)])
            for b in reversed(longs):
                self._decode_paths(self.rows[b], long(b), self.long_d)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self.graph_pool):
                    top = self._decode_paths(self.rows[b], long(b), self.long_d)
                self.long_graphs[b] = (g, top)
            self.pool.release(0)
        if lean:                                                           # cheaper steps, so prompt passes get more of the GPU
            self.prefill([(list(range(1000, 1040)), 0)])
            self.leaning = True
            for b in reversed([b for b in self.buckets if b >= 32]):
                self._decode(self.rows[b])
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self.graph_pool):
                    top = self._decode(self.rows[b])
                self.lean_graphs[b] = (g, top)
            self.leaning = False
            self.pool.release(0)

    def _slots(self, n, max_len, J):
        self.d.alloc(n + 1, max_len, self.pool)
        return SpecSlots(n, max_len, J, self.lim, self.half, self.pool, self.n_seqs, self.n_paths, self.prefixes)

    def _aux(self):
        return dict.fromkeys(self.d.TARGET_LAYERS)

    def _context(self, aux, pos, slot) -> None:
        self.d.context([aux[i] for i in self.d.TARGET_LAYERS], pos.long(), slot.long())

    def _restart(self, slots) -> None:
        self.s.n_acc.index_fill_(0, slots, 0)
        self.s.ring.pend.index_fill_(0, slots, 0)

    def _decode(self, rows):
        if self.paths(rows.shape[0]) > 1:
            return self._decode_paths(rows, self.paths(rows.shape[0]))
        s, B, T = self.s, rows.shape[0], self.T
        home = s.sloc[rows.long()].contiguous()
        M, idx = min(B * T, round(B * (self.lean if self.leaning else self.verify_len(B)))), rows.long()
        pos0, cur = s.pos[idx] + s.n_acc[idx], s.cur[idx]
        s.pos.index_copy_(0, idx, pos0)
        r = s.ring
        r.begin(idx)
        dr = self.d.draft(cur, pos0, s.samp, rows)
        toks, lay = torch.cat([cur[:, None], dr.tok], 1), UNIFORM
        if M < B * T:
            lay = allot(torch.where(rows[:, None] == s.n, -1.0, dr.conf), M)               # padding rows get no drafts
            seq, ix = lay.seq.long(), lay.idx.long()
        else:
            seq, ix = torch.arange(B, device="cuda").repeat_interleave(T), self.off.repeat(B)
        toks, pos, rslot = toks[seq, ix], (pos0[seq] + ix).int(), rows[seq]
        qn, v = self._new(M, GK * GD, dtype=F32), self._new(M, GV * GD, dtype=BF16)
        kn, gram = self._new(M, GK * GD, dtype=F32), self._new(B, GK, 16, 16, 2, dtype=F32)

        def gdn(gi, l, y, hid, o):
            call("gdn_conv", B, T, r.R, s.hist.shape[2], y, y.shape[1], hid @ l.w_ba, l.conv_w, l.a_log, l.dt_bias, rows,
                 r.n_acc, r.base, r.pend, s.hist[gi], qn, kn, r.kn[gi], v, r.gate[gi], *lay[:2], None, None)
            call("gdn_rule", B, T, r.R, r.lim, s.ssm[gi], rows, r.base, r.pend, qn, kn, gram, r.kn[gi], v,
                 r.gate[gi], r.delta[gi], o, *lay[:2], None, None, home, home,
                 None if s.scale is None else s.scale[gi])
        aux = self._aux()
        got = self._head(*self._layers(toks, pos, rslot, gdn, aux=aux, T=T, B=B, lay=lay), pos, rslot, dr, T, lay)
        r.end(idx)
        self._context(aux, pos, rslot)
        top = got.new_full((B, T), -1)                                     # rows not checked match no draft
        top[seq, ix] = got
        hit = dr.tok == top[:, :-1]
        if lay is not UNIFORM:
            hit &= self.off[:-1] < lay.len[:, None] - 1                    # the last checked row has no draft to judge
        n = hit.int().cumprod(1).sum(1) + 1
        s.n_acc.index_copy_(0, idx, n.int())
        s.cur.index_copy_(0, idx, top.gather(1, n[:, None] - 1)[:, 0])
        self._still()
        return torch.cat([top, n[:, None]], 1)

    def find(self, ids: list[int]) -> Saved | None:
        """The longest saved prefix that ends before the last token of `ids`."""
        hits = [p for p in self.pool.saved if len(p.ids) < len(ids) and ids[:len(p.ids)] == p.ids]
        return max(hits, key=lambda p: len(p.ids), default=None)

    def _copy_page(self, src: int, dst: int) -> None:
        for t in (self.s.k, self.s.v, self.d.k, self.d.v):
            t[:, dst] = t[:, src]

    def claim(self, ids: list[int], taken: set) -> int | None:
        """A store index for the state after prefix `ids`, which a prompt pass is about to read; None if it is kept already."""
        pool = self.pool
        if not self.prefixes or any(p.ids == ids for p in pool.saved):
            return None
        free = [i for i in range(self.prefixes) if i not in taken and all(p.at != i for p in pool.saved)]
        if not free:
            old = next((p for p in pool.saved if p.at not in taken), None)
            if old is None:
                return None
            pool.saved.remove(old)
            pool.drop(old.pages)
            free = [old.at]
        return free[0]

    def keep(self, slot: int, ids: list[int], at: int) -> None:
        """After the pass that read past the end of `ids` and stored the state there at `at`: keep its K/V pages too."""
        pool, n = self.pool, len(ids)
        if n % PAGE and not pool.free:
            return                                                          # memory is short: sequences go first
        pages = pool.held[slot][:n // PAGE]
        pool.refs.update(pages)
        if n % PAGE:
            own = pool.take(1)
            self._copy_page(pool.held[slot][n // PAGE], own[0])
            pages = pages + own
        pool.saved.append(Saved(ids, pages, at))

    def load(self, slot: int, p: Saved) -> None:
        """Put the slot, whose memory begins with the whole pages of prefix p, in the state p ended in."""
        s, pool, k = self.s, self.pool, len(p.ids)
        if p in pool.saved:                                                 # most recently used; it may have been dropped by now, its state is
            pool.saved.remove(p)                                            # still in the store until the next save
            pool.saved.append(p)
        if k % PAGE:
            self._copy_page(p.pages[-1], pool.held[slot][k // PAGE])
        dst, src = s.sloc[slot:slot + 1].long(), s.store + p.at
        s.ssm.index_copy_(1, dst, s.ssm[:, src:src + 1])
        if s.scale is not None:
            s.scale.index_copy_(1, dst, s.scale[:, src:src + 1])
        s.hist[:, slot, :CONV_W - 1] = s.store_hist[:, p.at]

    def _still(self) -> None:
        """The padding slot never advances."""
        for t in (self.s.pos, self.s.n_acc, self.s.ring.pend):
            t[self.s.n:self.s.n + 1].zero_()

    def _decode_paths(self, rows, K, d=None):
        """Like `_decode`, with K draft paths per sequence over one shared past, all rows checked. As in draft.Stream the target picks
        its token after every row and the path that agrees with the picks for longest wins. `d`: the drafter with longer blocks.

        A long step can leave more accepted tokens in a sequence's journal than a step without paths, which reads and writes the same slot,
        has room for: a step with paths has to come between (Scheduler)."""
        d, s, B, r = d or self.d, self.s, rows.shape[0], self.s.ring
        T, far = d.T, d.T > self.T
        off = torch.arange(T, device="cuda") if far else self.off
        idx, P = rows.long(), B * K
        pos0, cur = s.pos[idx] + s.n_acc[idx], s.cur[idx]
        s.pos.index_copy_(0, idx, pos0)
        r.begin(idx)
        score, cand = d.scores(cur, pos0, rows)
        dr = torch.stack([paths(score[b], cand[b], K) for b in range(B)])                      # [B, K, T - 1]
        toks = torch.cat([cur[:, None, None].expand(B, K, 1), dr], 2).reshape(-1)
        seq, own = rows.repeat_interleave(K, output_size=P).contiguous(), s.path[:P]           # a path's sequence, a path's slot
        pos = (pos0.repeat_interleave(K, output_size=P)[:, None] + off).reshape(-1).int()
        old = s.sloc[idx]
        s_rd = old.repeat_interleave(K, output_size=P).contiguous()
        s_wr = torch.full((B, K), -1, device="cuda", dtype=torch.int32)
        s_wr[:, 0] = s.spare[:B]
        s_wr = s_wr.reshape(-1).contiguous()
        M = P * T
        qn, v = self._new(M, GK * GD, dtype=F32), self._new(M, GV * GD, dtype=BF16)
        kn, gram = self._new(M, GK * GD, dtype=F32), self._new(P, GK, 16, 16, 2, dtype=F32)
        hist, h_rd, h_wr, first_path = s.hist, seq, own, 0
        if far:                                                            # the 3 inputs before each sequence's next go where gdn_conv looks
            hist, first_path, last3 = self.long_hist, s.n + 1, torch.arange(CONV_W - 1, device="cuda")
            at_seq, acc = self.n_paths + torch.arange(B, device="cuda"), s.n_acc[idx].long()[:, None]
            hist[:, at_seq[:, None], acc + last3] = s.hist[:, idx[:, None], acc.clamp_max(self.T) + last3]
            h_rd, h_wr = at_seq.int().repeat_interleave(K, output_size=P).contiguous(), (own - first_path).contiguous()

        def gdn(gi, l, y, hid, o):
            call("gdn_conv", P, T, r.R, hist.shape[2], y, y.shape[1], hid @ l.w_ba, l.conv_w, l.a_log, l.dt_bias, seq,
                 r.n_acc, r.base, r.pend, hist[gi], qn, kn, r.kn[gi][first_path:], v, r.gate[gi][first_path:], None, None, h_rd, h_wr)
            call("gdn_rule", P, T, r.R, r.lim, s.ssm[gi], seq, r.base, r.pend, qn, kn, gram, r.kn[gi], v,
                 r.gate[gi], r.delta[gi], o, None, None, seq, own, s_rd, s_wr, None if s.scale is None else s.scale[gi])
        aux = self._aux()
        each = own.repeat_interleave(T, output_size=M).contiguous()
        h, x = self._layers(toks, pos, each, gdn, aux=aux, T=T, B=P, ctx=seq)
        top = self._head(h, x, pos, seq.repeat_interleave(T, output_size=M).contiguous()).view(B, K, T)
        # rows with the same tokens before them are one row to the output: take the pick from the first such path
        order = torch.arange(K, 0, -1, device="cuda")
        same = (dr[:, :, None] == dr[:, None]).int().cumprod(3)                                 # [seq, path, other path, tokens agreed on]
        first = (same * order[:, None]).argmax(2)
        top = torch.cat([top[:, :1, :1].expand(B, K, 1), top[:, :, 1:].gather(1, first)], 2)
        n = (dr == top[:, :, :-1]).int().cumprod(2).sum(2) + 1
        win = (n * K + order).argmax(1)
        b = torch.arange(B, device="cuda")
        n, top, w = n[b, win], top[b, win], own.view(B, K)[b, win].long()
        # the winner's rows become the sequence's
        at = pos0.long()[:, None] + off
        page, src = s.where[1][idx[:, None], at // PAGE].long(), s.where[1][w, 0].long()[:, None]
        for t in (s.k, s.v):
            t[:, page, :, at % PAGE] = t[:, src.expand_as(at), :, at % PAGE]
        if far:                                                            # the first rows as they are, then the last 3 accepted inputs
            keep = torch.cat([off[:self.T].expand(B, -1), n[:, None].clamp_min(self.T) + last3], 1)
            s.hist[:, idx] = hist[:, (w - first_path)[:, None], keep]
        else:
            s.hist[:, idx] = s.hist[:, w]
        ent = (r.base[idx] + r.pend[idx]).long()[:, None] + off
        for t in (r.kn, r.gate, r.delta):
            t[:, idx[:, None], ent % r.R] = t[:, w[:, None], ent % r.R]
        done = r.pend[idx] >= r.lim                                                             # the state was written: change places
        s.sloc.index_copy_(0, idx, torch.where(done, s.spare[:B], old))
        s.spare[:B] = torch.where(done, old, s.spare[:B])
        r.end(idx)
        self._context({i: a.view(B, K, T, -1)[b, win].reshape(B * T, -1) for i, a in aux.items()}, at.reshape(-1),
                      rows.repeat_interleave(T, output_size=B * T))
        s.n_acc.index_copy_(0, idx, n.int())
        s.cur.index_copy_(0, idx, top.gather(1, n[:, None] - 1)[:, 0])
        self._still()
        return torch.cat([top, n[:, None]], 1)


class Request:
    def __init__(self, ids: list[int], max_new: int, emit, eos: tuple[int, ...] = (), sampling: Sampling = GREEDY,
                 marks: tuple[int, ...] = ()):
        self.sampling, self.marks = sampling, marks                       # marks: prompt lengths worth saving for later prompts
        self.prefix: Saved | None = None
        self.reused = 0                                                   # prompt tokens taken from a saved prefix
        self.ids, self.max_new, self.emit, self.eos = ids, max_new, emit, eos   # emit(list of (request, token, done))
        self.n, self.slot, self.pending, self.done = 0, -1, 0, False     # pending: queued steps not read yet
        self.since = time.perf_counter()
        self.read = 0                                                     # prompt tokens read
        self.kept, self.long = 3.0, False                                 # running mean of min(tokens kept, 8) a step; its last step was a long one
        self.cancel = False                                               # set it and the request ends at its next token
        self.prompt, self.out = len(ids), []                              # its own length; what was generated


class Scheduler(threading.Thread):
    """Admits waiting requests into free slots and keeps one decode step queued ahead of the host.

    While sequences are being written, prompts are read in passes between the steps, so a long document does not stop the others: 4 x `chunk`
    tokens while at most FEW are being written; with more, from `chunk` up to that as the backlog grows, so that their pauses stay short. A
    share `short` of a pass goes first to prompts with at most SMALL tokens left, the rest in order of arrival, longer prompts a little later (WEIGHT). With nothing to write, passes are as
    large as they can be.

    K/V memory is taken as sequences grow. When the pool runs dry the newest request gives its memory back and waits; later it reads its
    prompt and its own answer so far and goes on (`preempted` counts this).

    A request stops being scheduled once the queued steps must reach max_new; EOS is seen one step late and the extra
    token is dropped."""

    def __init__(self, b: Batcher, chunk: int = 2048, short: float = 0.5):
        super().__init__(daemon=True)
        self.gpu: list = []                                                # with a trace: GPU time of each pass and step
        self.trace: list | None = None                                    # a list to record (time, what, size) of everything queued
        self.b, self.chunk, self.short = b, chunk, short                   # short: share of a pass that goes to the shortest prompts
        self.filling: list[Request] = []                                   # admitted, prompt not read to its end
        self.waiting: deque[Request] = deque()
        self.cv = threading.Condition()
        self.free = list(range(b.s.n))[::-1]
        self.run_set: list[Request] = []
        self.inflight: deque = deque()
        self.steps = self.tokens = self.preempted = self.off = 0
        self.error: str | None = None
        self.closed = False

    def close(self) -> None:
        """End the thread once everything submitted is done, so that it lets go of the engine's memory."""
        with self.cv:
            self.closed = True
            self.cv.notify()

    # queued results the host may run ahead of (2 measured: no faster under load, first tokens one step later)
    AHEAD = 1
    MIX = True                                                             # while prompts are read, the others' next tokens ride in the pass
    RIDE = 4096                                                            # prompt tokens left to read from which they do
    SMALL = 1024                                                           # prompt tokens left up to which a prompt goes ahead of its turn
    WEIGHT = 0.5 * 75e-6                                                   # seconds a prompt queues later per token left (half its reading time)
    RIDE_ROWS = 4096                                                       # rows of such a pass (0.37 s pauses at 64 mixed requests)
    FEW = 16                                                               # sequences being written up to which passes are always full
    STRETCH = 1024                                                         # rows a pass may grow by to finish the prompt it would cut
    FIRST = 256                                                            # answer tokens a request gets memory for at the start
    UP, DOWN, DECAY = 4.8, 4.2, 0.85                                       # long steps while Request.kept, averaged, is high (draft.Stream)
    SPARE = 2                                                              # pages per running request that stay free when one is admitted

    def _need(self, r: Request) -> int:
        return self.b.pool.need(len(r.ids) + min(r.max_new - r.n, self.FIRST) + self.b.MARGIN)

    def _grow(self) -> None:
        """Before a step is queued: pages for every position it can reach."""
        pool, T = self.b.pool, getattr(self.b, "reach", 1)
        for r in list(self.run_set):
            while r in self.run_set and r.n + r.pending < r.max_new:
                more = pool.need(r.prompt + r.n + (r.pending + 1) * T + self.b.MARGIN) - len(pool.held[r.slot])
                if more <= 0:
                    break
                if pool.room(more):
                    last = pool.need(r.prompt + r.max_new + self.b.MARGIN) - len(pool.held[r.slot])
                    pool.extend(r.slot, min(max(more, min(4, last)), len(pool.free)))
                elif self.inflight:                                         # something may be finished, and nobody is paused mid-step
                    self._pop()
                else:
                    self._preempt((self.run_set + self.filling)[-1])

    def _preempt(self, r: Request) -> None:
        (self.run_set if r in self.run_set else self.filling).remove(r)
        self.b.pool.release(r.slot)
        self.free.append(r.slot)
        r.ids, r.read, r.pending = r.ids[:r.prompt] + r.out, 0, 0
        r.long = False
        self.preempted += 1
        with self.cv:
            self.waiting.appendleft(r)

    def submit(self, r: Request) -> None:
        with self.cv:
            self.waiting.append(r)
            self.cv.notify()

    def run(self) -> None:
        torch.set_grad_enabled(False)
        try:
            self._loop()
        except Exception as e:  # noqa: BLE001
            import traceback
            self.error = repr(e) + traceback.format_exc()
            raise

    def _push(self, top: torch.Tensor, reqs: list[Request]) -> None:
        h = torch.empty(top.shape, dtype=torch.int64, pin_memory=True)     # cached by PyTorch's pinned allocator
        h.copy_(top, non_blocking=True)
        e = torch.cuda.Event()
        e.record()
        self.inflight.append((h, e, reqs))

    def _pop(self) -> None:
        h, e, reqs = self.inflight.popleft()
        t0 = time.perf_counter()
        e.synchronize()
        if self.trace is not None:                                         # how long the host waited for the GPU
            self.trace.append((t0, "done", len(reqs), 0, time.perf_counter() - t0))
        out = []
        for r, ts in zip(reqs, h.tolist()):
            for t in ([ts] if isinstance(ts, int) else ts[:ts[-1]]):       # one token, or a verify step's accepted ones
                if r.done:
                    break
                r.n += 1
                r.out.append(t)
                r.done = r.n >= r.max_new or t in r.eos or r.cancel
                out.append((r, t, r.done))
                if r.done:
                    self.run_set.remove(r)
                    self.free.append(r.slot)
                    self.b.pool.release(r.slot)
            r.pending -= 1
            if not isinstance(ts, int):
                r.kept = self.DECAY * r.kept + (1 - self.DECAY) * min(ts[-1], 8)
        self.tokens += len(out)
        if out:
            out[0][0].emit(out)

    def _riders(self) -> list[Request]:
        """With MIX: wait for the queued steps, then the running sequences whose next token can go in a prompt pass, so the weights
        are read once for both. A rider reads from where its recurrent state was last written (the start of its last step, with the
        batcher's lim = 1): the tokens that step accepted, then its pending one -> {request: first position read}."""
        while self.inflight:
            self._pop()
        self._grow()                                                       # room for the token each, before it is written
        live = [r for r in self.run_set if r.n < r.max_new]
        if not live:
            return {}
        s, i = self.b.s, torch.tensor([r.slot for r in live], device="cuda")
        ring = getattr(s, "ring", None)
        at, acc, pend = (x[i].tolist() if x is not None else [0] * len(live) for x in (s.pos, getattr(s, "n_acc", None), ring and ring.pend))
        ok = {r: p for r, p, a, q in zip(live, at, acc, pend) if q == 0 and p + a == r.prompt + len(r.out) - 1}
        self.off += len(live) - len(ok)                                    # should stay 0: the host's count matches the GPU's
        return ok

    def _fill(self, riders: dict | None = None) -> None:
        riders = riders or {}
        """Queue one prompt pass (with `riders`: also their next token each)."""
        left = {r: len(r.ids) - r.read for r in self.filling}              # in order of arrival
        short = sorted(self.filling, key=left.get)
        if riders:
            room = self.RIDE_ROWS - sum(len(r.out) + r.prompt - a for r, a in riders.items())
        elif self.run_set:
            room = 4 * self.chunk
            if len(self.run_set) > self.FEW:                               # with many, only a backlog earns a long pause
                room = min(max(self.chunk, sum(left.values()) // 16), 4 * self.chunk)
        else:
            room = max(self.b.pass_rows, min(left[short[0]], self.b.lone_rows))
        got = dict.fromkeys(self.filling, 0)
        small = [r for r in short if left[r] <= self.SMALL]
        turn = sorted(self.filling, key=lambda r: r.since + self.WEIGHT * left[r])     # by arrival, but a long one lets a shorter one just behind it by
        for group, share in ((small, int(room * self.short)), (turn, room)):
            for r in group:
                n = max(0, min(left[r] - got[r], share - sum(got.values())))
                got[r] += n
        cut = next((r for r in turn if 0 < left[r] - got[r] <= self.STRETCH and got[r]), None)
        if cut:                                                            # else its last few tokens wait for a pass of their own
            got[cut] = left[cut]
        take = [r for r in self.filling if got[r]]
        parts = [(i, r.read, r.read + got[r]) for i, r in enumerate(take)]
        snaps, taken = [], set()                                           # prefixes to keep, read in this pass
        for i, r in enumerate(take):
            for m in sorted(r.marks) if self.b.prefixes else ():
                if r.read + (CONV_W - 1) <= m <= r.read + got[r]:
                    at = self.b.claim(r.ids[:m], taken)
                    if at is not None:
                        snaps.append((i, m, at))
                        taken.add(at)
        for r in take:
            r.read += got[r]
        jobs = [(r.ids, r.slot) for r in take]
        for r, a in riders.items():                                        # what its last step accepted, and its pending token
            seq = r.ids[:r.prompt] + r.out
            jobs.append((seq, r.slot))
            parts.append((len(jobs) - 1, a, len(seq)))
        t0 = time.perf_counter()
        if self.trace is not None:
            ev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            ev[0].record()
        first = self.b.fill(jobs, parts, snaps)
        if self.trace is not None:
            ev[1].record()
            self.gpu.append(("pass", sum(got.values()), ev))
        if self.trace is not None:                                         # when the pass was queued, its size, and how long queuing took
            self.trace.append((t0, "pass", sum(got.values()), len(take), time.perf_counter() - t0))
        for i, m, at in snaps:
            self.b.keep(take[i].slot, take[i].ids[:m], at)
        ends = [i for i, r in enumerate(take) if r.read == len(r.ids)]
        fin = [take[i] for i in ends]
        for r in fin:
            r.pending = 1
            self.run_set.append(r)
            self.filling.remove(r)
        for r in riders:
            r.pending += 1
            r.long = False                                                 # a pass writes the recurrent state
        ends += range(len(take), len(jobs))
        if ends:
            self._push(first[torch.tensor(ends, device="cuda")], fin + list(riders))

    def _loop(self) -> None:
        s, wide = self.b.s, False
        while True:
            with self.cv:
                while not (self.waiting or self.run_set or self.inflight or self.filling):
                    if self.closed:
                        return
                    self.cv.wait()
                self.waiting = deque(r for r in self.waiting if not r.cancel)
                new, pool = [], self.b.pool                                 # in order of arrival, while slots and memory last
                while self.waiting and self.free:
                    r, busy = self.waiting[0], len(self.run_set) + len(self.filling) + len(new)
                    p = self.b.find(r.ids) if self.b.prefixes else None
                    k = self._need(r) + self.SPARE * busy                                                 # leave the others room to grow
                    if p and not pool.room(k - len(p.ids) // PAGE, p) and not busy:
                        p = None
                    if not p and not pool.room(k) or p and k - len(p.ids) // PAGE > len(pool.free):
                        break
                    self.waiting.popleft()
                    r.slot, r.prefix = self.free.pop(), p
                    pool.reserve(r.slot, len(r.ids) + min(r.max_new - r.n, self.FIRST) + self.b.MARGIN, p and p.pages[:len(p.ids) // PAGE])
                    if p:                                                                                 # before anything can drop it
                        pool.refs.update(p.pages)
                    new.append(r)
            if self.trace is not None and new:
                self.trace.append((time.perf_counter(), "admit", len(new), sum(len(r.ids) for r in new), 0.0))
            if new:
                self.b.start([(r.ids, r.slot) for r in new], [r.sampling for r in new])
                for r in new:
                    if r.prefix:
                        self.b.load(r.slot, r.prefix)
                        pool.drop(r.prefix.pages)
                        r.read = r.reused = len(r.prefix.ids)
                        r.prefix = None
                self.filling += new
            ride = self.MIX and self.run_set and sum(len(r.ids) - r.read for r in self.filling) >= self.RIDE
            riders = self._riders() if ride else {}
            if self.filling:
                self._fill(riders)
            t1 = time.perf_counter()
            self._grow()
            if self.trace is not None and time.perf_counter() - t1 > 0.005:
                self.trace.append((t1, "grow", 0, 0, time.perf_counter() - t1))
            live = [] if riders else [r for r in self.run_set if r.n + r.pending < r.max_new]
            if live:
                B, longs = next(b for b in self.b.buckets if b >= len(live)), getattr(self.b, "long_graphs", {})
                if any(r.long for r in live) and self.b.paths(B) == 1:     # their journals first need a step with paths; the others wait for it
                    live = [r for r in live if r.long]
                    B = next(b for b in self.b.buckets if b >= len(live))
                elif B in longs:
                    kept = sum(r.kept for r in live) / len(live)
                    wide = kept > self.UP or wide and kept >= self.DOWN
                far = wide and B in longs and self.b.paths(next(b for b in self.b.buckets if b >= len(self.run_set))) > 1
                rows = self.b.rows[B]
                rows.copy_(torch.tensor([r.slot for r in live] + [s.n] * (B - len(live)), dtype=torch.int32, pin_memory=True),
                           non_blocking=True)
                lean = getattr(self.b, "lean_graphs", {})
                g, top = longs[B] if far else (lean if self.filling and len(live) > self.FEW and B in lean else self.b.graphs)[B]
                if self.trace is not None:
                    ev = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                    ev[0].record()
                g.replay()
                if self.trace is not None:
                    ev[1].record()
                    self.gpu.append(("step", len(live), ev))
                    self.trace.append((time.perf_counter(), "step", len(live), B, 0.0))
                for r in live:
                    r.pending += 1
                    r.long = far
                self._push(top, live)
                self.steps += 1
            while self.inflight and (len(self.inflight) > self.AHEAD or not live):
                self._pop()


def generate(b: Batcher, prompts: list[list[int]], max_new: int,
             sampling: list[Sampling] | None = None, eos: tuple[int, ...] = ()) -> tuple[list[list[int]], float]:
    """Offline helper: run all prompts to max_new tokens or one of `eos`; returns tokens and wall seconds."""
    out, left, ev = {i: [] for i in range(len(prompts))}, [len(prompts)], threading.Event()
    sch = Scheduler(b)

    def emit(batch):
        for r, t, done in batch:
            out[r.tag].append(t)
            left[0] -= done
        if not left[0]:
            ev.set()
    t0 = time.perf_counter()
    for i, p in enumerate(prompts):
        r = Request(p, max_new, emit, eos, sampling[i] if sampling else GREEDY)
        r.tag = i
        sch.submit(r)
    sch.start()
    while not ev.wait(1.0):
        if sch.error:
            raise RuntimeError(sch.error)
    took = time.perf_counter() - t0
    sch.close()
    sch.join()
    return [out[i] for i in range(len(prompts))], took
