# chonkengine-dual-sparks

A C++20 and CUDA inference engine for Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`). It runs the model across two NVIDIA DGX Sparks with a 1M-token context and serves an OpenAI-compatible API. It also runs on one Blackwell GPU with enough memory.

- **6.3 to 8.6x faster than official vLLM on DGX Spark:** about 166 tokens/s for one user on two Sparks (145 to 176 tokens/s at 215K context, 124 to 128 tokens/s at 1M context), 443 tokens/s in total for eight (up to 448 peak), and up to 9,607 tokens/s long-context prefill (8,105 tokens/s across 1M tokens), versus 19 to 27 tokens/s decode and 2,457 tokens/s prefill for Mistral's official single-Spark vLLM recipe, with 4x the context window (1M vs 262K) and no quality, feature, or driver downsides.
- **No conversion step:** it loads the official Hugging Face checkpoint directly.
- **Complete API:** streaming, reasoning effort, tool calls, JSON schema, images and prefix caching.

[Performance](#performance) · [Quality](#quality) · [Recommended setup](#recommended-setup) · [Quick start](#quick-start) · [Options](#options) · [Architecture](docs/architecture.md) · [Blood components](blood/README.md)

## Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/throughput-dark.svg">
  <img alt="Total output speed on two DGX Sparks: 166 tokens/s with 1 user, 214 with 2, 307 with 4 and 443 with 8" src="docs/throughput-light.svg" width="720">
</picture>

| Users at once | Total tokens/s | Per user |
|---:|---:|---:|
| 1 | 166 | 166 |
| 2 | 214 | 107 |
| 4 | 307 | 77 |
| 8 | 443 | 55 |

One user is the average of seven task types: prose (130), code generation (182), code editing (212, peak 254), code review (137), incident reports (154), math (178) and tool calls (266 cold, 338 mean with cross-request suffix caching, peak 376). Text that is easy to predict runs faster, because more drafts are accepted.

| Other workloads, one user | Result |
|---|---:|
| Forced tool call, with thinking (cold) | 199 to 324 tokens/s |
| 4K-token cold prefill | 0.50 s (8,691 tokens/s) |
| 32K-token cold prefill | 3.4 s (9,607 tokens/s) |
| 215K-token cold prefill | 22.7 s (9,523 tokens/s) |
| 215K-token decode (cold / warm) | 145 / 176 tokens/s (`p95 ITL 20.0 to 23.9 ms`) |
| 1M-token cold prefill (1,000,429 tokens) | 123.4 s HTTP (8,105 tokens/s) / 123.4 s GPU (8,109 tokens/s) |
| 1M-token decode (cold / warm) | 124 / 128 tokens/s HTTP (`131 / 133` engine, `p95 ITL 29.4 to 30.1 ms`) |
| Warm 215K / 1M prefix-cache hit (first token) | 0.08 s / 0.13 s |
| Concurrent 215K decode during 6K peer prefill | 144 tokens/s (`p95 ITL 21.1 ms`) |

**How it was measured:** two DGX Sparks over dual-rail RoCEv2, default settings with a 1M context (`--checkpoint-interval 4096`), the 32K FR-Spec draft shortlist (`CHONKENGINE_MTP_ID_MAP`), and the fine-tuned MTP safetensors overlay (`CHONKENGINE_MTP_OVERLAY`), no other traffic. Multi-user decode throughput (1 to 8 users) and forced tool call speed were measured on 2026-12-28 (verified neutral in step latency on 2026-12-31); all prefill, long-context (4K to 1M), and concurrent interference rows were measured on 2026-12-31 with sequence-parallel owned-row prefill (`CHONKENGINE_SP_PREFILL=1`) and CUDA Graph node priority (`CHONKENGINE_GRAPH_NODE_PRIO=1`).

### Comparison with official vLLM on DGX Spark

The [official vLLM DGX Spark recipe](https://recipes.vllm.ai/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`vllm#75682`) runs single-Spark TP=1 capped at 262K context (`--gpu-memory-utilization 0.65`) and requires upgrading DGX OS from driver R580 to R595+ for Marlin MoE PTX loading; official SGLang does not publish a DGX Spark (`sm_121`) recipe. Independent measurements of Mistral's official vLLM build on DGX Spark ([single-Spark A/B](https://github.com/prestonlogan/Mistral5-NemoChonk-Nano-Single-DGX-Spark), [benchmark matrix](https://github.com/lifeidle/mistral-5-nano-nemochonk-95b-benchmarks)) compared with our two-Spark server:

| Metric | Official vLLM (1x DGX Spark, TP=1) | `chonkengine-dual-sparks` (2x DGX Spark, TP=2) | Speedup |
|---|---:|---:|---:|
| 1 user decode | 19.3 to 26.5 tokens/s | 166 tokens/s | **6.3x to 8.6x** (~3.1 to 4.3x per Spark) |
| 4 users total | 60.6 to 65.6 tokens/s | 307 tokens/s | **4.7x to 5.1x** |
| Long-prompt prefill | 2,457 tokens/s (27K) | 9,607 tokens/s (32K) / 9,523 (215K) | **3.9x** |
| Context window | 262,144 tokens | 1,048,576 tokens | **4.0x** |
| DGX OS driver | R595+ required (`620.73`) | Stock R580 (`580.196`) | No driver upgrade |

Note: vLLM numbers are from published single-Spark runs using separate prompt suites, so cross-engine ratios are directional rather than identical-prompt A/B tests.

## Quality

The default weights save time on narrow decode steps by reading GDP QKV projections in 5 bits (block-32 Q5), the screened LM head in 6 bits (Q6), the remaining dense projections (`shared`, `dense`, `gdp_wo`, `dsa`) in 6-bit OCP MXFP6 (`E2M3`), and MoE `down_proj` in 8-bit symmetric Q8 (`T <= 32`), while retaining 8-bit MXFP8 and BF16 for prefill. These checks compare them with BF16 and 8-bit weights:

| Check | Result |
|---|---|
| Difference from BF16 weights (mean KL & perplexity, 9,000 tokens, 6 domains) | KL 0.00536 (T=1) and 0.00527 (T=4); PPL 4.341 (T=1) / 4.339 (T=4) vs 4.336 BF16 (`1.0008x` to `1.0011x`) |
| The same at 40K tokens of context (2,992 tokens) | KL 0.00536 (T=1), 0.00556 (T=4), 0.00533 (T=8); PPL 2.479 to 2.481 vs 2.480 to 2.481 BF16 (`0.9996x` to `1.0002x`), top-1 0.975 to 0.978 |
| Exact 262,144-vocab TP=2 full-vocabulary comparison (1,536 tokens, 6 domains) | PPL 4.065 (T=1) / 4.071 (T=4) vs 4.070 / 4.071 BF16 (`0.9987x` to `1.0000x`, dNLL -0.0013 / 0.0000); exact tail beyond top-256 is +0.00041 to +0.00043 KL |
| 7-domain live intelligence suite (`scripts/quality_eval.py`, TP=2 1M ctx) | 173/174 (99.4% in 82.9 s: Python 30/30, STEM 30/30, tools 20/20, JSON schema 20/20, long context 12/12, Pixtral vision 12/12, math CoT 49/50 with 1 hit on `max_tokens=1024`) |
| Paired BFCL v4 tools and German evals (120 tasks, Q5+FR-Spec vs Q6) | -2.5 points (95% interval -7.0 to +2.1, McNemar p=0.45); LiveCodeBench 24/25 (96%) |
| Coding at high effort, 400 paired answers (Q6 vs 8-bit) | 73.8% solved, against 73.2% with 8-bit weights (difference +0.5 points, 95% interval -2.9 to +3.9) |
| Coding at low and high effort, 468 earlier paired answers | -1.1 points (95% interval -4.4 to +2.3) |

The coding runs rule out a large loss, not one of 2 or 3 points. The 400- and 468-answer runs used one rank on an RTX PRO 6000; the 120-task tools and German comparison ran on the two-Spark server at concurrency 8.

**4-bit trunk weights are available but off.** Reading all 32 GDP QKV layers in 4 bits pushes KL to 0.0080 (above the 0.007 limit). Selective 4/6 NVFP4 is enabled by default for the MTP draft layer (`CHONKENGINE_NVFP4_46=1`, zero effect on target logits) while 4-bit trunk layers (`CHONKENGINE_GDP_QKV_LAYERS`) remain opt-in; uniform 5-bit Q5 delivers most of the gain with lower KL across all domains.

## Recommended setup

- **Use the defaults.** They are the fastest settings that passed the quality checks: `--spec auto`, `--kv fp8`, `--fp8-gdp` and `--fp8-lm-head`, with 5-bit Q5 copies for GDP QKV, 6-bit MXFP6 E2M3 copies for remaining dense decode projections, a screened 6-bit LM head on narrow decode steps, sequence-parallel owned-row prefill for `T >= 512`, and ITL-deadline adaptive prefill slicing for low-jitter mixed serving. Add a frequency-ranked 32K draft map via `CHONKENGINE_MTP_ID_MAP` for another 3 to 4% gain at 0 KL, or pass a fine-tuned MTP safetensors overlay (`--mtp-overlay` / `CHONKENGINE_MTP_OVERLAY`) with an embedded `mtp_id_map` tensor from [`svpg-labs/mistral5-nano-mtp-overlay`](https://huggingface.co/svpg-labs/mistral5-nano-mtp-overlay) for a zero-overhead MTP acceptance lift.
- **Install the same build on both Sparks.** The message format between the ranks changes between versions. Both also need the same `CHONKENGINE_*` settings; they compare weight formats at startup and stop on a mismatch.
- **Leave the cache sizes on auto.** With `--checkpoint-interval 4096`, the engine keeps about 40 GiB free on each Spark (target floor 24 GiB).
- **Choose the effort per request.** Set `reasoning_effort` to `low` for quick answers, and `high` or `max` for hard problems.
- **Set `--api-key`** when the server listens on more than localhost.
- **Watch `/health`.** It returns 503 at once when the second Spark's process dies, and after about 10 s when it hangs.

Tested on DGX OS 7.6.0 with kernel 7.0.0-1028-nvidia, driver 580.196.07 and CUDA 13.0.88.

Seeded constrained requests (including forced tool calls and structured outputs with a fixed seed) automatically use deterministic one-token decoding even when `CHONKENGINE_CONSTRAINED_SPEC=1`; unseeded requests keep full constrained speculation speed.

## Quick start

### 1. Download the checkpoint

About 59 GB. For two Sparks, put it at the same path on both.

```bash
./scripts/download_mistral5_nano.sh ~/models/NemoChonk-Nano-95B-A7B-Preview
```

### 2. Build

On each DGX Spark, with CUDA 13.0 or newer:

```bash
cmake --preset spark
cmake --build --preset spark -j
```

For an RTX PRO 6000, use the `blackwell` preset instead. When [Blood](https://github.com/anomalyco/blood) (`blood`) is installed, CMake also builds the Blood RDMA proxy and host acceleration libraries automatically; pass `-DCHONKENGINE_USE_BLOOD=OFF` to build with the C++ fallback paths (see [blood/README.md](blood/README.md)).

### 3. Serve on two Sparks

On the first Spark. Replace the address with its own address on the direct link:

```bash
./build/apps/chonkengine-serve \
  --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview \
  --tp-size 2 --tp-rank 0 --tp-master 192.168.100.10 \
  --host 0.0.0.0 --port 8002 --api-key "$API_KEY"
```

On the second Spark, with the same `--tp-master`:

```bash
./build/apps/chonkengine-serve \
  --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview \
  --tp-size 2 --tp-rank 1 --tp-master 192.168.100.10
```

By default, the engine uses QSFP port 0 (`rocep1s0f0` and `roceP2p1s0f0`) and auto-detects each rail's IPv4 RoCEv2 GID index. If your machines are wired on QSFP port 1 (for example on Dell Pro Max GB10 systems or Sparks using the second port), pass `--tp-rail-a rocep1s0f1 --tp-rail-b roceP2p1s0f1`. You can check active device names with `ibv_devinfo`, and pass `--tp-gid N` if you need to override the auto-selected GID index.

### 4. Send a request

```bash
curl http://127.0.0.1:8002/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "mistral-5-nano", "reasoning_effort": "low",
       "messages": [{"role": "user", "content": "Explain RDMA in two sentences."}]}'
```

`scripts/e2e_verify.py --base-url http://127.0.0.1:8002` checks streaming, tool calls, JSON schema, images, long context and caching. It sends no API key, so run it against a server started without one.

### One GPU

Without the `--tp-*` flags the engine uses one GPU. The weights take about 76 GiB of its memory. A 96 GB RTX PRO 6000 ran with `--ctx 131072`:

```bash
./build/apps/chonkengine-serve \
  --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview --ctx 131072
```

## Options

`chonkengine-serve --help` lists every flag. These matter most:

| Flag | Default | Purpose |
|---|---|---|
| `--ctx N` | 1048576 | Longest context, in tokens |
| `--max-running N` | 32 | Requests that run at the same time |
| `--spec auto\|mtp\|lookup\|none` | `auto` | Speculative decoding: the model's own drafts, prompt lookup, or both |
| `--tp-size`, `--tp-rank`, `--tp-master` | 1, 0, 192.168.100.10 | Two-Spark setup |
| `--tp-rail-a`, `--tp-rail-b`, `--tp-gid` | `rocep1s0f0`, `roceP2p1s0f0`, `auto` | RDMA devices and RoCEv2 GID index (`auto` picks IPv4 RoCEv2 per rail) |
| `--checkpoint-interval N` | 4096 | Token stride between GDP prefix-cache checkpoints |
| `--mtp-overlay FILE` | off | Optional fine-tuned MTP safetensors overlay (pure MTP or EAGLE-3 L12/26/39 fusion; supports embedded `mtp_id_map`) |
| `--no-vision` | off | Skip the image encoder |

For debugging against the original weights, use `--dense bf16 --bf16-gdp --bf16-lm-head --kv bf16`. That also turns the 5-bit and 6-bit copies off.

| Endpoint | Purpose |
|---|---|
| `/v1/chat/completions`, `/v1/models` | OpenAI-compatible API |
| `/health`, `/metrics` | Health check and Prometheus metrics |
| `/get_server_info`, `/get_load`, `/tokenize` | SGLang-style helpers |

## Development

```bash
# Frontend, scheduler and request tests without CUDA (macOS or Linux)
cmake --preset cpu-dev && cmake --build --preset cpu-dev -j
ctest --preset cpu-dev --output-on-failure

# All tests on a Spark
cmake --preset spark-dev && cmake --build --preset spark-dev -j
CHONKENGINE_TEST_TEKKEN=~/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json \
  ctest --preset spark-dev --output-on-failure
```

To check a change to the kernels or weight formats, score it with `chonkengine-smoke --score-text` and compare with `scripts/compare_decode_score.py`. `scripts/quality_eval.py` runs the task suite against a server. To train a custom MTP or EAGLE-3 overlay from feature dumps, see `scripts/train_eagle3_mtp.py`.

## License and credits

Apache-2.0, see [LICENSE](LICENSE). Based on [`qwengine-dual-sparks`](https://github.com/totally-tim/qwengine-dual-sparks) and [`cinference`](https://github.com/satellitedown/cinference), with decode work ported from [`nemochonk-nano-95b-dgx-spark`](https://github.com/claidler/nemochonk-nano-95b-dgx-spark). [NOTICE](NOTICE) has the full list. The model weights have their own license.
