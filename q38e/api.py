"""OpenAI-style chat endpoint (streaming or not) over the batched scheduler (ASGI, run with uvicorn). Sampling fields a request
leaves out come from `defaults` (the checkpoint's generation_config); unsupported ones are refused, never silently changed."""
from __future__ import annotations

import asyncio
import json
import time
import uuid

from .batch import Request, Scheduler
from .sample import Sampling


class Api:
    SHORT = 512                                                             # a shorter prefix is read again sooner than saved

    def __init__(self, sch: Scheduler, tok, eos: tuple[int, ...], defaults: dict | None = None):
        self.defaults, self.turn = defaults or {}, tok.convert_tokens_to_ids("<|im_end|>")
        self.sch, self.tok, self.eos, self.max_len = sch, tok, eos, sch.b.s.max_len

    def _emit(self, loop):
        def deliver(batch):
            for r, t, done in batch:
                r.queue.put_nowait((t, done))
        return lambda batch: loop.call_soon_threadsafe(deliver, batch)          # one wake-up per step, not per token

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                m = await receive()
                await send({"type": m["type"] + ".complete"})
                if m["type"] == "lifespan.shutdown":
                    return
        body = b""
        while True:
            m = await receive()
            body += m.get("body", b"")
            if not m.get("more_body"):
                break

        async def reply(code, obj):
            await send({"type": "http.response.start", "status": code, "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": json.dumps(obj).encode()})
        if scope["path"] == "/v1/models":
            return await reply(200, {"object": "list", "data": [{"id": "q38e", "object": "model"}]})
        if scope["path"] == "/health":
            return await reply(500 if self.sch.error else 200, {"status": "error" if self.sch.error else "ok", "running": len(self.sch.run_set),
                                                               "waiting": len(self.sch.waiting), "paused_so_far": self.sch.preempted})
        if scope["path"] != "/v1/chat/completions":
            return await reply(404, {"error": {"message": "unknown path"}})
        try:
            q = json.loads(body)
            stop = q.pop("stop", None) or []
            stop = [stop] if isinstance(stop, str) else list(stop)
            sampling = Sampling.from_request(q, self.defaults)
            ids = list(self.tok.apply_chat_template(q["messages"], add_generation_prompt=True, tokenize=True, return_dict=False,
                                                    **(q.get("chat_template_kwargs") or {})))
        except Exception as e:  # noqa: BLE001 - whatever is wrong with the request is the client's to fix
            return await reply(400, {"error": {"message": f"{type(e).__name__}: {e}"}})
        if self.sch.error:
            return await reply(500, {"error": {"message": self.sch.error[-500:]}})
        room = self.max_len - self.sch.b.MARGIN - len(ids)
        limit = q.get("max_completion_tokens") or q.get("max_tokens") or room
        if not 1 <= limit <= room:
            return await reply(400, {"error": {"message": f"prompt {len(ids)} + {limit} tokens exceeds {self.max_len - self.sch.b.MARGIN}"}})
        r = Request(ids, limit, self._emit(asyncio.get_running_loop()), () if q.get("ignore_eos") else self.eos, sampling, self._marks(ids, q))
        r.queue = asyncio.Queue()
        self.sch.submit(r)
        gone = asyncio.ensure_future(self._gone(receive))
        head = {"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(time.time()), "model": q.get("model") or "q38e"}
        stream, got, n = bool(q.get("stream")), [], 0

        async def event(choices, **more):
            o = {**head, "object": "chat.completion.chunk", "choices": choices, **more}
            await send({"type": "http.response.body", "body": b"data: " + json.dumps(o).encode() + b"\n\n", "more_body": True})
        if stream:
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/event-stream")]})
        try:
            async for text, n, reason in self._text(r, stop, limit, gone):
                if text and stream:
                    await event([{"index": 0, "delta": {"content": text}}])
                got.append(text)
        finally:                                                            # also when the client went away
            r.cancel = True
            gone.cancel()
        usage = {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n,
                 "prompt_tokens_details": {"cached_tokens": r.reused}}
        if stream:
            await event([{"index": 0, "delta": {}, "finish_reason": reason}])
            await event([], usage=usage)
            return await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})
        await reply(200, {**head, "object": "chat.completion", "usage": usage, "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "".join(got)}, "finish_reason": reason}]})

    def _marks(self, ids: list[int], q: dict) -> tuple[int, ...]:
        """Where another prompt may part from this one: after the system message, and after the last message. What follows that, the start of
        the answer, is written differently once the answer is part of the conversation."""
        ends = [i + 2 for i, t in enumerate(ids) if t == self.turn]
        marks = ends[-1:] + (ends[:1] if q["messages"][0].get("role") == "system" else [])
        return tuple(m for m in set(marks) if self.SHORT <= m < len(ids))

    async def _text(self, r: Request, stop: list[str], limit: int, gone):
        """Pieces of the answer: (new text, tokens so far, why it ended or None). Text that may be the start of a stop string is held back."""
        from tokenizers.decoders import DecodeStream
        dec, inner = DecodeStream(skip_special_tokens=True), self.tok._tokenizer
        held, n, done, keep = "", 0, False, max(map(len, stop), default=1) - 1
        while not done:
            get = asyncio.ensure_future(r.queue.get())
            await asyncio.wait({get, gone}, return_when=asyncio.FIRST_COMPLETED)
            if not get.done():
                get.cancel()
                yield "", n, "abort"
                return
            t, done = get.result()
            n += 1
            held += dec.step(inner, t) or ""
            cut = min((i for i in map(held.find, stop) if i >= 0), default=-1)
            if cut >= 0:
                yield held[:cut], n, "stop"
                return
            give = len(held) if done else max(0, len(held) - keep)
            yield held[:give], n, ("stop" if t in r.eos else "length") if done else None
            held = held[give:]

    @staticmethod
    async def _gone(receive) -> None:
        while (await receive())["type"] != "http.disconnect":
            pass
