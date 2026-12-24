# qwen38-engine

**Qwen3.8-27B writes 256 websites at the same time, all done in under a minute, on one GPU.**

This is an inference engine for [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), Alibaba's open model, on one NVIDIA RTX PRO 6000
Blackwell (96 GB). It answers up to 256 requests at once through the usual OpenAI chat format.

![256 homepages written by one GPU in one run](docs/wall.jpg)

Those are the 256 homepages from run 7 below, in order, with none left out. Each is a single HTML file with its artwork drawn in code. The model
wrote them, so a few have overlapping text or a plain first screen.

## Results

### 256 websites

`examples/websites.py` asks for 256 different homepages (64 businesses, each in 4 cities and styles) at the same moment. Eight runs, every one
we made with this prompt:

| Run | Complete pages | All 256 done | First done | Half done | Tokens |
|---|---:|---:|---:|---:|---:|
| 1 | 256 of 256 | 53.8 s | 17.6 s | 36.8 s | 279,563 |
| 2 | 256 of 256 | 48.7 s | 15.1 s | 35.6 s | 264,169 |
| 3 | 256 of 256 | 53.0 s | 14.8 s | 36.6 s | 282,397 |
| 4 | 256 of 256 | 46.3 s | 17.2 s | 34.9 s | 268,690 |
| 5 | 256 of 256 | 51.5 s | 17.6 s | 37.9 s | 283,489 |
| 6 | 256 of 256 | 52.7 s | 16.4 s | 36.0 s | 276,653 |
| 7 | 256 of 256 | 51.6 s | 16.8 s | 36.0 s | 280,967 |
| 8 | 256 of 256 | 48.7 s | 18.0 s | 35.3 s | 273,116 |

The clock starts when the requests are sent. Before that the server loads the model and answers a warm-up round. All 256 had started writing
within 2.2 seconds in every run. The prompt asks for pages under 60 lines; pages of up to 80 lines took 54 to 65 seconds.

### The same websites on other engines

The same model, card type and 256 prompts, two runs per setup, on 24 December 2026:

| Engine | All 256 done |
|---|---:|
| **This engine** | **46.3 to 53.8 s** (8 runs) |
| vLLM 0.35, MTP 2 | 92.7 and 111.2 s |
| vLLM 0.35, MTP 3, more memory | 96.6 and 98.4 s |
| vLLM 0.35, MTP 2, more memory | 97.7 and 100.7 s |
| vLLM 0.35, MTP 1, more memory | 99.4 and 100.7 s |
| vLLM 0.35, no drafting | 112.2 and 118.2 s |
| SGLang 0.5.22, DFlash2, with hanxiao's speed patches | 115.4 and 119.2 s |
| SGLang 1.0.1, DFlash2 | 117.7 and 118.6 s |
| vLLM 0.35, no drafting, more memory | 118.9 and 121.7 s |
| SGLang 1.0.1, no drafting | 129.7 and 139.5 s |
| vLLM 0.35, DFlash2 | 139.1 and 146.8 s |

Every setup but vLLM without drafting ran out of memory for all 256 requests at once, so some requests waited for a place. Two runs had one or two
pages that hit the length limit unfinished. These results are for Qwen3.8-27B only; other models run at other speeds.

### Chat

Output tokens per second on MT-Bench, all engines on the same type of cloud machine with the same client:

| Requests at once | This engine | SGLang 0.5.22 + DFlash2 | vLLM 0.35 | vLLM 0.35 + DFlash2 |
|---:|---:|---:|---:|---:|
| 1 | **259** | 210 | 63 | 199 |
| 8 | **1,372** | 1,004 | 452 | 1,026 |
| 32 | **3,251** | 2,239 | 1,279 | 1,872 |
| 128 | **5,775** | 3,352 | 2,572 | 2,103 |
| 256 | **6,182** | 3,371 | 2,986 | not measured |

- One run each, greedy, up to 512 new tokens, thinking off. Three more runs of ours at 128 and 256 gave 5,643 to 5,703 and 6,190 to 6,231.
- The other engines ran on 19 and 20 December 2026, this one on 23 and 24 December.
- Accuracy: 95.7% on GSM8K, and 477 of 500 on MATH-500 with thinking on, where vLLM gets 480 with the same settings.
- With long documents among the chats and 128 requests at once, vLLM without a draft model starts the longest documents sooner.

The numbers are in [`results`](results).

## Run it

You need an RTX PRO 6000 Blackwell. The first start downloads the weights.

```bash
git clone https://github.com/magni-hq/qwen38-engine && cd qwen38-engine
docker build -t qwen38-engine .
docker run --gpus all -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface qwen38-engine
```

Then, in another terminal:

```bash
pip install aiohttp
python examples/websites.py        # open websites/index.html
```

Without the card, you can use a [Modal](https://modal.com) account:

```bash
pip install modal && modal setup
modal run modal_app.py             # open websites/index.html
```

Any OpenAI client works with `http://localhost:8000/v1` and the model name `q38e`. The server has no login, so don't put it on the open internet.

| Option | Meaning | Default |
|---|---|---:|
| `--slots` | most requests at once | 256 |
| `--max-len` | most tokens in one request, prompt and answer | 32,768 |
| `--kv-tokens` | tokens of memory shared by all requests | what fits |
| `--prefixes` | prompt beginnings kept for follow-up messages | 48 |

Tool calls, structured output, penalties and logprobs are not supported, and the server refuses them. Text only, no images. It runs on this
card only: the kernels are compiled for its architecture.

## How it works

- **Own GPU kernels.** The model's steps run as a few fused CUDA kernels ([`kernels.cu`](q38e/kernels.cu), [`glu.cu`](q38e/glu.cu)) on
  NVIDIA's 4-bit version of the weights.
- **Drafting for every request.** A small draft model, [DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2), guesses the next tokens and
  the big model checks them, for all 256 requests together. The big model decides every token.
- **One shared pool of memory.** Requests take memory as they grow, so short and long ones fit side by side.

## Credits

The model is by Alibaba's Qwen team, its 4-bit version by NVIDIA and the draft model by z-lab. [NOTICE](NOTICE) lists the work this builds on.
Apache-2.0.
