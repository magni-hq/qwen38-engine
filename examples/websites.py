"""Ask for 256 different websites at the same moment and save them all.

    python examples/websites.py --url http://127.0.0.1:8000 --out websites

Writes one HTML file per site, index.html with all of them on one page, and timing.json. Works with any OpenAI-style server."""
from __future__ import annotations

import argparse
import asyncio
import html
import json
import time
from pathlib import Path

import aiohttp

SUBJECTS = """a ramen bar|a surf school|a cactus shop|a jazz club|a planetarium|a bakery that only makes croissants|a retro arcade|a bike repair shop
a deep sea museum|a hot air balloon company|a tea house|a record store|a tiny house builder|a dinosaur park|a ski lodge|a flower farm
a barber shop|a chess cafe|a drone racing league|a beekeeper|a sourdough class|a space tourism company|a cat cafe|a pottery studio
a skate park|a pizza truck|a night market|a lighthouse hotel|a boxing gym|a kite festival|a toy train museum|a gelato shop
a climbing gym|a film camera store|a mushroom farm|a sailing club|a haunted house tour|a robot repair shop|a wedding band|a taco stand
a botanical garden|a magic shop|a treehouse hotel|a sneaker store|a chocolate factory|a dog groomer|a volcano tour|a comic book store
a karaoke bar|an ice rink|a fishing charter|a bubble tea shop|a yoga retreat|a vintage car rental|a puppet theatre|a coffee roaster
a stargazing camp|a tattoo studio|a goat cheese dairy|a trampoline park|a library on a boat|a noodle factory|a rooftop cinema|a bonsai nursery""".replace("\n", "|").split("|")
STYLES = ["bold and playful with huge type and bright flat colours", "dark with glowing neon accents", "warm retro 1970s colours and rounded shapes",
          "clean and airy with one strong accent colour and big simple shapes"]
PLACES = ["Lisbon", "Osaka", "Toronto", "Oaxaca"]


def prompts():
    return [f"Build the homepage of {s} in {PLACES[k]}. Look: {STYLES[k]}. One complete HTML file with all CSS inside it. "
            "A big hero that fills the first screen, then two short sections and a footer. Draw any artwork with CSS shapes, inline SVG or emoji: "
            "no JavaScript at all, and no external files, images or fonts. Keep the whole file under 60 lines, with one or two small drawings and short CSS. Reply with the HTML only."
            for k in range(4) for s in SUBJECTS]


async def ask(s, url: str, model: str, prompt: str, limit: int, t0: float) -> dict:
    r = {"first_s": None, "text": "", "tokens": None, "finish": None}
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": limit, "stream": True, "temperature": 1.0, "top_p": 0.95,
            "top_k": 20, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    async with s.post(url + "/v1/chat/completions", json=body) as a:
        if a.status != 200:
            raise SystemExit(f"the server answered {a.status}: {(await a.text())[:300]}")
        async for line in a.content:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            d = json.loads(line[5:])
            for c in d.get("choices") or []:
                new = (c.get("delta") or {}).get("content")
                if new:
                    r["first_s"] = r["first_s"] or round(time.perf_counter() - t0, 2)
                    r["text"] += new
                r["finish"] = c.get("finish_reason") or r["finish"]
            r["tokens"] = (d.get("usage") or {}).get("completion_tokens", r["tokens"])
    r["done_s"] = round(time.perf_counter() - t0, 2)
    return r


async def wave(url: str, model: str, ps: list[str], limit: int) -> tuple[list[dict], float]:
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=1800), read_bufsize=2 ** 22) as s:
        t0 = time.perf_counter()
        return await asyncio.gather(*(ask(s, url, model, p, limit, t0) for p in ps)), time.perf_counter() - t0


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--url", default="http://127.0.0.1:8000")
    a.add_argument("--model", default="q38e")
    a.add_argument("--out", default="websites")
    a.add_argument("--no-warmup", action="store_true", help="skip the 256 short requests sent before the clock starts")
    o = a.parse_args()
    if not o.no_warmup:
        asyncio.run(wave(o.url, o.model, [f"Write a short poem about paper boats, number {i}." for i in range(256)], 200))
    sites, wall = asyncio.run(wave(o.url, o.model, prompts(), 7500))
    out = Path(o.out)
    out.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(sites):
        t = s.pop("text")
        s["complete"] = s["finish"] == "stop" and "</html>" in t.lower()
        (out / f"{i:03}.html").write_text(t.split("```html")[-1].split("```")[0] if "```" in t else t, encoding="utf-8")
    tiles = "".join(f'<a href="{i:03}.html" title="{html.escape(SUBJECTS[i % 64])}"><iframe src="{i:03}.html" loading="lazy" sandbox tabindex="-1"></iframe></a>'
                    for i in range(len(sites)))
    (out / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>256 websites</title><style>body{margin:0;display:grid;grid-template-columns:repeat(8,1fr);gap:4px;background:#111}"
        "a{display:block;aspect-ratio:8/5;overflow:hidden;container-type:inline-size}iframe{width:1280px;height:800px;border:0;pointer-events:none;"
        f"transform-origin:0 0;transform:scale(calc(100cqw/1280px))}}</style>{tiles}", encoding="utf-8")
    ends, n = sorted(s["done_s"] for s in sites), sum(s["tokens"] or 0 for s in sites)
    summary = {"sites": len(sites), "complete": sum(s["complete"] for s in sites), "all_done_s": round(wall, 2), "all_started_s": max(s["first_s"] or 0 for s in sites),
               "first_done_s": ends[0], "half_done_s": ends[len(ends) // 2 - 1], "tokens": n, "tokens_per_s": round(n / wall)}
    (out / "timing.json").write_text(json.dumps({**summary, "each": sites}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
