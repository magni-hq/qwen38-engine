"""The batched scheduler and its page pool against a stand-in engine, without torch or a GPU: python tests/test_scheduler.py

The stand-in continues every prompt with tokens that depend only on the prompt and the position, so an answer is right only if pausing,
resuming, chunked reading and late steps all keep sequences in order. It also checks that no step writes outside its sequence's pages."""
import random
import sys
import types
from pathlib import Path


class Tensor:
    def __init__(self, v=None):
        self.v = v

    def __getitem__(self, i):
        return Tensor([self.v[j] for j in i.v]) if isinstance(i, Tensor) else self

    def copy_(self, x, **_):
        self.v = list(x.v) if isinstance(x.v, list) else x.v
        return self

    def tolist(self):
        return self.v

    shape = ()


torch = types.ModuleType("torch")
torch.tensor = lambda v, **_: Tensor(v)
torch.zeros = torch.empty = lambda *_, **__: Tensor()
torch.int32 = torch.int64 = torch.uint8 = None
torch.Tensor = Tensor
torch.set_grad_enabled = lambda _: None
torch.cuda = types.SimpleNamespace(Event=lambda: types.SimpleNamespace(record=lambda: None, synchronize=lambda: None))
functional = types.ModuleType("torch.nn.functional")
sys.modules |= {"torch": torch, "torch.nn": types.ModuleType("torch.nn"), "torch.nn.functional": functional}
torch.nn = sys.modules["torch.nn"]
torch.nn.functional = functional
pkg = types.ModuleType("q38e")
pkg.__path__ = [str(Path(__file__).resolve().parent.parent / "q38e")]
sys.modules["q38e"] = pkg
model = types.ModuleType("q38e.model")
for n in "BF16 CONV_W F32 FFN FP8 GD GK GV H HD NKV NL NQ QKV Model Ring gdn_state is_attn".split():
    setattr(model, n, 4)
model.Model = model.Ring = object
sys.modules["q38e.model"] = model
ops = types.ModuleType("q38e.ops")
ops.attn_scratch = ops.call = None
sys.modules["q38e.ops"] = ops
sample = types.ModuleType("q38e.sample")
for n in "GREEDY UNIFORM SamplingSlots allot paths".split():
    setattr(sample, n, None)
sample.Sampling = object
sys.modules["q38e.sample"] = sample
from q38e.batch import PAGE, PagePool, Scheduler, SpecBatcher, generate  # noqa: E402

T, EOS = 8, 7


def token(key, p):
    t = hash((key, p)) % 1000 + 10
    return EOS if t % 400 == 0 else t


class State:
    """Takes the tensor writes of save and load; what the state means is kept as the tokens it has seen."""

    def __init__(self, e, name):
        self.e, self.name = e, name

    def __getitem__(self, i):
        return self

    def long(self):
        return self

    def index_select(self, *_):
        return self

    def index_copy_(self, *_):
        pass

    def __setitem__(self, i, v):
        if self.name == "hist":                                             # load: [layers, slot, :3] = history in the store
            self.e.seq[i[1]] = list(self.e.stored[self.e.loading])
            self.e.reused += len(self.e.seq[i[1]])


class Pos:
    """s.pos: positions read per slot (the last token seen is not read yet)."""

    def __init__(self, e):
        self.e = e

    def __getitem__(self, i):
        return Tensor([len(self.e.seq[k]) - 1 for k in i.v])


class Engine:
    MARGIN, pass_rows, lone_rows = 2 * T + 2, 4608, 32768
    T, prefixes = T, 0

    def __init__(self, slots, max_len, positions, rng):
        self.pool, self.rng, self.seq = PagePool(slots, max_len, positions), rng, {}
        self.s = types.SimpleNamespace(n=slots, store=0, scale=None, sloc=State(self, "sloc"), ssm=State(self, "ssm"),
                                       hist=State(self, "hist"), store_hist=State(self, "store_hist"), pos=Pos(self))
        self.stored, self.reused = {}, 0
        self.buckets = [2 ** i for i in range(10) if 2 ** i < slots] + [slots]
        self.rows = {b: Tensor() for b in self.buckets}
        self.graphs = {b: (types.SimpleNamespace(replay=lambda b=b: self.step(b)), Tensor()) for b in self.buckets}

    def write(self, slot, end, start=None):
        pages = self.pool.held[slot]
        assert end <= len(pages) * PAGE, "a step left its sequence's memory"
        for i in range((end - 1 if start is None else start) // PAGE, (end - 1) // PAGE + 1):
            assert self.pool.refs[pages[i]] == 1, "a step wrote to a page it shares"

    find, claim, keep, load = SpecBatcher.find, SpecBatcher.claim, SpecBatcher.keep, SpecBatcher.load

    def _copy_page(self, src, dst):
        assert src != dst and self.pool.refs[dst] == 1

    def start(self, jobs, sampling):
        for ids, slot in jobs:
            self.seq[slot] = []

    def fill(self, jobs, parts, snaps=()):
        first = [None] * len(jobs)
        for i, m, at in snaps:                                              # the state after position m, read in this pass
            q, a, e = parts[i]
            assert a + 3 <= m <= e and len(self.seq[jobs[q][1]]) == a
            self.stored[at] = list(jobs[q][0][:m])
        for q, a, e in parts:
            ids, slot = jobs[q]
            if e == len(ids) and self.seq[slot] == ids:                      # a rider: its last token is the one not yet read
                self.write(slot, e, a)
                first[q] = token(ids[0], e)
                self.seq[slot].append(first[q])
                continue
            assert len(self.seq[slot]) == a
            self.seq[slot] += ids[a:e]
            self.write(slot, e, a)
            if e == len(ids):
                first[q] = token(ids[0], e)
                self.seq[slot].append(first[q])
        return Tensor(first)

    def step(self, b):
        out = []
        for slot in self.rows[b].v:
            if slot == self.s.n:
                out.append([0] * T + [0])
                continue
            q = self.seq[slot]
            self.write(slot, min(len(q) + T - 1, self.pool.max_len)) if self.live(slot) else None
            new = [token(q[0], len(q) + i) for i in range(T)]
            n = self.rng.randint(1, T)
            q += new[:n]
            out.append(new + [n])
        self.graphs[b][1].v = out

    def live(self, slot):
        return slot in self.pool.held


class Long(Engine):
    """Also takes steps of 16 tokens at small batch sizes. The journal of a sequence holds what its last step accepted, and a step without
    paths has room for 8 of those."""
    reach, MARGIN = 2 * T, 4 * T + 2

    def __init__(self, *a):
        super().__init__(*a)
        self.paths, self.journal, self.taken = lambda b: {1: 6, 2: 4, 4: 2}.get(b, 1), {}, 0
        self.long_graphs = {b: (types.SimpleNamespace(replay=lambda b=b: self.long_step(b)), Tensor()) for b in (1, 2, 4)}

    def fill(self, jobs, parts, snaps=()):
        for q, _, _ in parts:
            self.journal[jobs[q][1]] = 0
        return super().fill(jobs, parts, snaps)

    def step(self, b, T=T):
        slots = [x for x in self.rows[b].v if x != self.s.n]
        assert self.paths(b) > 1 or all(self.journal[x] <= 8 for x in slots), "a step overran a journal"
        out = []
        for slot in self.rows[b].v:
            if slot == self.s.n:
                out.append([0] * T + [0])
                continue
            q = self.seq[slot]
            self.write(slot, min(len(q) + T - 1, self.pool.max_len)) if self.live(slot) else None
            n = self.rng.randint(1, T)
            out.append([token(q[0], len(q) + i) for i in range(T)] + [n])
            q += out[-1][:n]
            self.journal[slot] = n
        (self.graphs if T == 8 else self.long_graphs)[b][1].v = out

    def long_step(self, b):
        self.taken += 1
        self.step(b, 16)


def waves(seed):
    """A few requests at a time, then many at once, again and again."""
    import threading

    from q38e.batch import Request
    rng, done = random.Random(seed), threading.Event()
    e = Long(16, 4096, 16 * 1024, rng)
    sch, open_, left, made = Scheduler(e), [0], [200], [0]

    def send(k):
        for _ in range(min(k, left[0])):
            left[0] -= 1
            open_[0] += 1
            made[0] += 1
            sch.submit(Request([500_000 + made[0]] + [1] * rng.choice((20, 200, 3000)), rng.randint(1, 400), emit, (EOS,), None))

    def emit(batch):
        for r, t, end in batch:
            if end:
                assert r.out == [token(r.ids[0], r.prompt + i) for i in range(len(r.out))], "a wrong answer"
                open_[0] -= 1
        if left[0] and open_[0] <= 3 and rng.random() < .1:
            send(rng.choice((1, 2, 12)))
        if not open_[0]:
            send(1) if left[0] else done.set()
    send(2)
    sch.start()
    while not done.wait(.2):
        assert not sch.error, sch.error
    assert len(e.pool.free) == e.pool.count - 1 and not sch.off
    return e.taken


class Caching(Engine):
    prefixes = 6

    def keep(self, slot, ids, at):
        assert self.stored[at] == ids and self.seq[slot][:len(ids)] == ids
        Engine.keep(self, slot, ids, at)

    def load(self, slot, p):
        self.loading = p.at
        Engine.load(self, slot, p)
        assert self.seq[slot] == p.ids


def chats(seed, positions):
    """Conversations that grow turn by turn over a few shared system prompts, all at once."""
    import threading

    from q38e.batch import Request
    rng = random.Random(seed)
    e = Caching(12, 4096, positions, rng)
    sch, left, done = Scheduler(e), [0], threading.Event()
    systems = [[200_000 + i] + [2] * rng.randint(500, 900) for i in range(3)]

    def ask(ids, turn, sys_len):
        r = Request(ids, rng.randint(1, 300), emit, (EOS,), None, (sys_len, len(ids) - 5))
        r.turn, r.sys_len = turn, sys_len
        left[0] += 1
        sch.submit(r)

    def emit(batch):
        for r, t, end in batch:
            if end:
                want = [token(r.ids[0], r.prompt + i) for i in range(len(r.out))]
                assert r.out == want, "a wrong answer"
                if r.turn < 5:                                              # the next prompt drops the last 5 tokens, as the template does
                    ask(r.ids[:r.prompt - 5] + r.out + [3] * rng.randint(5, 80) + [4] * 5, r.turn + 1, r.sys_len)
                left[0] -= 1
                if not left[0]:
                    done.set()
    for i in range(30):
        q = rng.choice(systems)
        ask(q + [5 + i] * rng.randint(10, 400) + [4] * 5, 0, len(q))
    sch.start()
    while not done.wait(.2):
        assert not sch.error, sch.error
    for p in e.pool.saved:
        e.pool.drop(p.pages)
    assert len(e.pool.free) == e.pool.count - 1 and not +e.pool.refs, "pages were lost"
    return e.reused, sch.preempted


def run(seed, n, slots, positions, max_len, longest, max_new, mix=False):
    rng = random.Random(seed)
    was, Scheduler.MIX = Scheduler.MIX, mix
    prompts = [[100_000 + i] + [1] * rng.randint(0, longest) for i in range(n)]
    seen, loop = [], Scheduler.run
    Scheduler.run = lambda self: (seen.append(self), loop(self))[1]
    e = Engine(slots, max_len, positions, rng)
    got, _ = generate(e, prompts, max_new, eos=(EOS,))
    Scheduler.run = loop
    for p, g in zip(prompts, got):
        want = []
        while len(want) < max_new and EOS not in want:
            want.append(token(p[0], len(p) + len(want)))
        assert g == want, (p[0], len(g), len(want))
    assert len(e.pool.free) == e.pool.count - 1, "pages were lost"
    assert not seen[0].off, "the host lost count of a sequence's length"
    Scheduler.MIX = was
    return seen[0].preempted


if __name__ == "__main__":
    assert run(0, 60, 16, 16 * 2048, 2048, 300, 400) == 0                   # ample memory: nobody is paused
    tight = [run(s, 80, 32, 5000, 4096, 200, 3000) for s in range(20)]          # short prompts, long answers: memory runs out
    assert sum(p > 0 for p in tight) > 15, tight
    run(1, 40, 8, 4200, 4096, 3000, 900)                                    # one sequence can need nearly everything
    print("ok, pauses per run:", tight)
    mixed = [run(s, 80, 32, 5000, 4096, 2000, 1500, mix=True) for s in range(10)] + [run(0, 60, 16, 16 * 2048, 2048, 1500, 400, mix=True)]
    print("ok, next tokens in prompt passes, pauses per run:", mixed)
    long = [waves(s) for s in range(12)]
    assert all(long), long
    print("ok, long steps per run:", long)
    both = [chats(s, p) for s in range(8) for p in (60_000, 9000)]
    assert all(r for r, _ in both), both
    print("ok, tokens reused and pauses:", both)
