"""OpenAI-compatible server for Qwen3.8-27B on one RTX PRO 6000: python -m q38e.serve

Streaming and plain chat completions, many requests at once, up to --max-len tokens each from one pool of memory."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

MODEL, DRAFTER = "nvidia/Qwen3.8-27B-NVFP4", "z-lab/Qwen3.8-27B-DFlash2"
CALIBRATION = ["Explain how tides work.", "Write a Go function that reverses a linked list.", "List five rivers as JSON.",
               "Wie funktioniert ein Dieselmotor?"]


def kernels() -> None:
    """Use the compiled kernels if there are any, else compile them once per version of the source (needs nvcc)."""
    from . import ops
    if ops.SO.exists() and ops.glu_so().exists():
        return
    tag = hashlib.sha256(ops.SRC.read_bytes() + ops.GLU_SRC.read_bytes()).hexdigest()[:12]
    ops.SO = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "q38e" / f"libq38e-{tag}.so"
    if not (ops.SO.exists() and ops.glu_so().exists()):
        print("compiling the kernels", flush=True)
        ops.build()


def room(slots: int) -> int:
    """Tokens of K/V that fit beside the weights, the recurrent state of `slots` sequences and the work space of a long prompt."""
    import torch

    from .batch import GD, GV, HD, NKV, NL
    from .draft import HD as DHD
    from .draft import NKV as DKV
    from .draft import NL as DL
    free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    state = (slots + 5) * (NL - NL // 4) * (GV * GD * GD * 2 + (1 << 20))          # 16-bit state, history and journal
    per_token = 4 * (NL // 4 * NKV * HD + DL * DKV * DHD)                          # K and V in BF16, target and drafter
    return int(free - state - 14 * 2 ** 30) // per_token


def load(model: str = MODEL, drafter: str = DRAFTER, slots: int = 256, max_len: int = 32768, positions: int = 0,
         prefixes: int = 48):
    """-> (engine, tokenizer, end-of-text ids, the checkpoint's generation_config). Takes a minute or two."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from .batch import SpecBatcher
    from .draft import DFlash2, Stream
    from .model import Model
    torch.set_grad_enabled(False)
    kernels()
    path, dpath = (p if Path(p).is_dir() else snapshot_download(p, allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt"])
                   for p in (model, drafter))
    tok, m = AutoTokenizer.from_pretrained(path), Model(path)
    cfg = json.loads((Path(path) / "generation_config.json").read_text())
    eos = cfg["eos_token_id"]
    d = DFlash2.pair(dpath, m, path, 1024)
    Stream(m, *d).calibrate([list(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True,
                                                         enable_thinking=False, return_dict=False)) for p in CALIBRATION])
    torch.cuda.empty_cache()
    positions = positions or room(slots + prefixes)
    if positions < max_len + 64:
        raise SystemExit(f"only {positions} tokens of K/V memory fit: lower --slots or --max-len")
    return SpecBatcher(m, d[0], slots, max_len, positions=positions, prefixes=prefixes), tok, tuple(eos) if isinstance(eos, list) else (eos,), cfg


def main() -> None:
    a = argparse.ArgumentParser(prog="python -m q38e.serve", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", default=MODEL, help="checkpoint folder or Hugging Face name (default %(default)s)")
    a.add_argument("--drafter", default=DRAFTER, help="DFlash2 drafter, folder or name (default %(default)s)")
    a.add_argument("--slots", type=int, default=256, help="most requests running at once (default %(default)s)")
    a.add_argument("--max-len", type=int, default=32768, help="most tokens in one request, prompt and answer (default %(default)s)")
    a.add_argument("--kv-tokens", type=int, default=0, help="tokens of shared K/V memory (default: what fits)")
    a.add_argument("--prefixes", type=int, default=48, help="prompt prefixes kept for follow-up prompts, 75 MB each (default %(default)s)")
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int, default=8000)
    o = a.parse_args()
    import uvicorn

    from .api import Api
    from .batch import Scheduler
    b, tok, eos, cfg = load(o.model, o.drafter, o.slots, o.max_len, o.kv_tokens, o.prefixes)
    sch = Scheduler(b)
    sch.start()
    print(f"ready on http://{o.host}:{o.port}/v1: {o.slots} slots, {(b.pool.count - 1 - b.n_paths) * 64} tokens of K/V memory", flush=True)
    uvicorn.run(Api(sch, tok, eos, cfg), host=o.host, port=o.port, log_level="warning")


if __name__ == "__main__":
    main()
