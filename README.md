# chonkengine-dual-sparks

C++20 and CUDA inference engine for Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), targeting two NVIDIA DGX Sparks (GB10, `sm_121a`) over dual-rail RoCEv2 (TP=2) and single Blackwell GPUs (`sm_121a` or `sm_120a`, TP=1).

Based on [`qwengine-dual-sparks`](https://github.com/totally-tim/qwengine-dual-sparks) and [`cinference`](https://github.com/satellitedown/cinference).

## Architecture and features

`chonkengine` loads the official consolidated Hugging Face safetensors checkpoint for `mistralai/NemoChonk-Nano-95B-A7B-Preview` directly without an offline conversion step.

- **40-block / 72-sublayer hybrid trunk**:
  - **3-stream BF16 Wide Residual** (`num_residuals = 3`, `dim = 3072`, `max_forget = 0.1`) with fused TP=2 RoCEv2 `AllReduce + WideRes write + dual-branch read + RMSNorm + optional MXFP8 pre-quantization` across all 76 trunk collective boundaries (overlapping `X` and `norm_w` preloads with RDMA RTT for `T <= 8`).
  - **32 Gated DeltaProduct (GDP) linear attention layers** (`24` Q/K/V heads, `k_dim = 128`, `v_dim = 64`, `num_householder = 3`, causal `conv1d` width 4, Mamba2 `RMSNorm(x * silu(z))`) with 2D-parallel `conv1d` + 2-stage L2-panelized (`512`-tok on GB10) pipelined chunked WY BF16 Tensor Core prefill (`m16n8k16` for `T >= 32`), 96-CTA single-warp zero-barrier register-resident FP32 state `S[64][128]` with bank-conflict-free `s_qk` swizzle (`j ^ (j >> 3)`) for decode, verify, and fold, and BF16 radix checkpoints (`6.94 MiB/slot/rank` at TP=2, preserving each slot's last hidden vector for MTP cache hits).
  - **8 NoPE Sparse MQA (DSA) attention layers** (`16` Q heads, `1` KV head, `head_dim = 256`, `top_k = 2048`) with a 64x64 FP8 Tensor Core Lightning Indexer (`m16n8k32`, 3 blocks/SM, GB10 16 MiB L2-capped aligned slabs) + 12-bit compacted exact ordered radix top-K, 3-block/SM BF16 Tensor Core prefill attention (reused 8 KiB K buffer, dense TP=2 query pairing, pipelined sparse gathers, and two-part BF16 probability residuals), 4-key double-buffered split-K decode attention, and paged `fp8_ds_mla` KV cache (`528 B/tok/layer`, about 6.75 GB for a full 1,048,576-token context across 8 trunk layers plus 1 MTP layer).
  - **28 Shortcut Latent MXFP4 MoE layers** (`512` routed experts, `top_k = 10`, `latent = 768`, `inter = 4096`, sharded to `2048/rank` at TP=2, `routed_scale = 3.16`, Clamped Squared-ReLU) and **4 Dense Clamped Squared-ReLU FFNs**.
  - **Blackwell `sm_120a`/`sm_121a` microscaling Tensor Cores**: 2/3-stage `cp.async` XOR-swizzled `ldmatrix_x4` `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.{e4m3.e4m3,e4m3.e2m1}.f32.ue8m0` for OCP MXFP8 dense GEMM (barrier-free register-B `small_m` for `T=9..32`, `BM=64/128, BN=128` GroupN=4 L2-swizzled prefill) and W4A8 MXFP4 expert-grouped MoE prefill (`TileM=64, TileN=128` up with 4-shuffle register-direct MXFP8 quant + `TileN=64` down), plus packed-HFMA2 FP16-activation MoE decode (`T <= 24`, pre-issued `w1` bursts, bank-conflict-free staging, 32-bit ordered routing, `52–64` regs/thread) and PDL-preloaded wave-balanced MXFP8 decode GEMV.
  - **Packed Shortcut-MoE + Mixer RoCEv2 AllReduce**: combines the `3072`-element mixer partial and `768`-element MoE latent partial into one `3840`-element fused RDMA AllReduce across all 28 MoE blocks and MTP (with early 12 MiB mixer publish overlapping dual-rail RoCEv2 behind MoE prefill on `T > 136`, suppressed unused BF16 post-mixer stores on prequantized MXFP8 FFNs, fused TP=2 MTP `AllReduce + RMSNorm / AddRMSNorm`, and GB10 `head_verify_topk`), removing 29 RDMA barriers per step and overlapping routed MoE with mixer work on `aux_stream` for `T <= 16`.
- **Built-in 3-token MTP and prompt lookup**: CUDA-graphed 1 to 3 depth MTP drafting for both single-user (`B=1`) and batched (`B=2..32`) decoding including batched first drafts after packed prefill (`mtp_layers.0`, BF16 KV cache), with exact greedy and lossless rejection-sampling verification (`temperature > 0`, `top_p`, `min_p = 0.005`), plus n-gram prompt lookup.
- **30-layer Pixtral Vision Encoder**: CUDA ViT (`2048` hidden, `16` heads, `6144` SwiGLU, interleaved complex 2D RoPE, channel-major 2x2 patch merger, GeLU-tanh projector), TP=2 sharded (`~1.67 GB/rank`), ~24 ms encode time on 224x224 images.
- **Tekken v15 and Mistral v15 wire protocol**: BPE tokenizer verified against `mistral-common==2.0.0rc1`, `[SYSTEM_PROMPT]` / `[AVAILABLE_TOOLS]` / `[MODEL_SETTINGS]` / `[INST]` / `[THINK]`..`[/THINK]` / `[TOOL_CALLS]..[ARGS]` formatting, `reasoning_effort` (`low`, `high`, `max`), forced `tool_choice`, and thinking-safe `json_schema` and `json_object` logit bitmasking.
- **Continuous batching and TinyLFU Radix Prefix Cache**: up to 32 concurrent requests, chunked (`2048` pure / `1024` mixed with active decode) and packed multi-request prefill, TP=2-negotiated KV and BF16 GDP checkpoint pools (auto-sizing to `4,194,304` KV tokens and `4,096` GDP checkpoints on dual 128 GB Sparks while holding >= 24 GiB headroom), CUDA graphs across `(B, T, max_keys)` buckets up to 1M, and OpenAI + SGLang HTTP endpoints (`/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`, `/get_server_info`, `/get_load`, `/tokenize`).

## Precision and speculation defaults

By default, `chonkengine-serve` uses the measured speed/quality configuration:

- **Routed experts**: OCP MXFP4 (`E2M1` + `UE8M0`).
- **Dense projections, GDP projections, and `lm_head`**: OCP MXFP8. Unscaled BF16 GDP projections (`wqkv_gate`, `wo`) and `lm_head` are quantized to OCP MXFP8 on GPU at load time, saving ~1.34 GB/rank and increasing live dual-Spark decode speed by 52 to 60% with 0.00% task accuracy drop and +0.0010 mean KL against BF16 GDP/head.
- **KV cache**: paged `fp8_ds_mla` (`--kv fp8`).
- **Speculation (`--spec auto`)**: adaptive MTP draft depth by batch size and temperature (2 drafts for `B <= 2, temp > 0`, 3 drafts for `B <= 2` greedy, and 1 draft for `B >= 3`, keeping the MTP KV cache contiguous).

Opt-out flags for checkpoint-exact debugging or validation:

- `--bf16-gdp`: keep the 32 GDP layers' `wqkv_gate` and `wo` projections in BF16.
- `--bf16-lm-head`: keep `output.weight` (`lm_head`) in BF16.
- `--kv bf16`: store DSA KV cache in BF16.
- `--dense bf16`: keep all dense weights in BF16.

## Measured performance and quality

### Isolated dual-Spark TP=2 throughput (`--ctx 1048576` + Pixtral-30L, CUDA 13.0.88)

Measured isolated on two NVIDIA DGX Sparks (`sm_121a`, 121 GiB unified memory each, dual-rail ConnectX-7 RoCEv2, `4,194,304` `fp8_ds_mla` KV tokens, `4,096` BF16 GDP checkpoints, Pixtral-30L vision, ~29 GiB free headroom per rank, 3.5 to 4 s warm weight load) over loopback HTTP (`chonkengine-serve`, default `--fp8-gdp --fp8-lm-head --spec auto`) on distinct code, systems, and long-context needle prompts:

| Workload (`chonkengine-serve`, default config) | Wall throughput | Pure decode / prefill | Notes |
|---|---:|---:|---|
| `B=1`, `t=1.0, min_p=0.005` (320 toks) | **89.2 tok/s** (best) / **78.9** (4-prompt avg) | **90.9 tok/s** (best) | `48.1%` accept on best prompt (`37%` 4-prompt mean) |
| `B=4`, `t=1.0, min_p=0.005` (1,280 toks) | **190.1 tok/s** (47.5/user) | **205.2–212.4 tok/s** | Batched first draft after packed prefill |
| `B=8`, `t=1.0, min_p=0.005` (2,560 toks) | **263.1 tok/s** (32.9/user) | **273.4 tok/s** | `0.228 s` TTFT, 1.59 tok/round |
| 41K cold prefill + sparse DSA needle (`41,016` toks) | **7.91 s** TTFT | **5,184.4 tok/s** prefill (`5,217.7` pure), **105.3 tok/s** decode | Exact needle recall (`TITAN-8841-DELTA`) |
| 41K warm Radix prefix cache hit (`40,960 / 41,007`) | **0.47 s** total | 99.9% cached (`0.078 s` prefill) | Exact 4-digit recall (`8841`) |

Microbenchmark throughput (`chonkengine-profile`, `--fp8-gdp --fp8-lm-head`, TP=2):

- Pure trunk prefill (`--prefill-breakdown`, `FUSED_RUN_TRUNK`): **5,945–5,969 tok/s** (`343.1–344.5 ms` for 2,048 dense tokens) and **4,823 tok/s** (`424.6 ms` for 2,048 tokens at 41K sparse offset).
- Diverse-token fused trunk (`--breakdown`, `FUSED_RUN_TRUNK`): `T=1` **14.24 ms**, `T=4` **17.73 ms**, `T=16` **33.06 ms**.
- Plain `B=1` `T=1` (`--no-mtp`): **70.14 tok/s** (`14.26 ms/step`; 2,048-token cold profile prefill **3,548 tok/s**).
- `B=1` MTP-3: **163.55 tok/s** at 90.6% accept (`22.74 ms/step`: `16.73 ms` T=4 trunk verify + `6.01 ms` CUDA-graphed 3-token MTP; 1,024-token prefill **2,231 tok/s**).
- `B=4` MTP-1: **372.49 tok/s** (`93.12 tok/s/user`, `21.14 ms/step`; 4,096-token prefill **3,743 tok/s**).
- `B=8` MTP-1 / MTP-3: **513.04 tok/s** (`29.24 ms/step` at 87.5% accept) / **785.14 tok/s** (`98.14 tok/s/user`, `37.89 ms/step`; 8,192-token prefill **4,224 tok/s**).

Earlier precision and speculation ablation (`6e082a5`, live HTTP on Python, prose, and math prompts):

| Serving config (`--ctx 1048576`, `kv=fp8_ds_mla`) | `B=1` `t=0.0` | `B=1` `t=1.0, min_p=0.005` | `B=4` `t=1.0` | `B=8` `t=1.0` |
|---|---:|---:|---:|---:|
| BF16 GDP/head (`--bf16-gdp --bf16-lm-head`), MTP-3 | 60.3 tok/s | 61.0 tok/s | 133.0 (33.3/user) | 163.0 (20.4/user) |
| `--fp8-gdp --bf16-lm-head`, MTP-3 | 71.4 tok/s | 72.8 tok/s | 148.6 (37.2/user) | 169.4 (21.2/user) |
| `--bf16-gdp --fp8-lm-head`, MTP-3 | 76.4 tok/s | 77.1 tok/s | 154.9 (38.7/user) | 170.2 (21.3/user) |
| `--fp8-gdp --fp8-lm-head`, no MTP (`--spec none`) | 65.1 tok/s | 67.0 tok/s | 166.3 (41.6/user) | 249.8 (31.2/user) |
| `--fp8-gdp --fp8-lm-head`, MTP-1 | 86.8 tok/s | 89.1 tok/s | 184.6 (46.2/user) | 243.5 (30.4/user) |
| `--fp8-gdp --fp8-lm-head`, MTP-2 | 83.4 tok/s | 95.8 tok/s | 165.9 (41.5/user) | 222.2 (27.8/user) |
| `--fp8-gdp --fp8-lm-head`, MTP-3 | 88.0 tok/s | 91.8 tok/s | 159.3 (39.8/user) | 176.6 (22.1/user) |
| Default (`--fp8-gdp --fp8-lm-head --spec auto`) | 88.1 tok/s | 97.5 tok/s | 183.2 (45.8/user) | 247.6 (31.0/user) |

### Quality and logit fidelity (`scripts/quality_eval.py`, 4x RTX PRO 6000 Blackwell, `--ctx 131072`)

Evaluated on 174 multi-domain tasks (50 CoT math, 30 unit-tested Python pass@1, 30 STEM/logic, 20 tool calling, 20 strict `json_schema`, 12 long-context 4K to 48K Sparse DSA needles, 12 Pixtral vision) plus 80 `reasoning_effort=high` math and Python tasks, alongside 299-row teacher-forced logit KL and perplexity against `--dense bf16 --kv bf16`:

| Precision and spec mode | `effort=low` (174) | `effort=high` (80) | Perplexity (ref `4.587`) | Mean KL vs BF16 ref | Top-1 match |
|---|---:|---:|---:|---:|---:|
| `--dense bf16 --kv bf16 --spec none` (reference) | 173/174 (99.43%) | 80/80 (100.0%) | 4.5873 | 0.0000 | 100.00% |
| BF16 GDP/head + `--kv bf16 --spec mtp` | 173/174 (99.43%) | n/a | 4.5216 | 0.0163 | 95.65% |
| BF16 GDP/head + `--kv fp8 --spec mtp` | 173/174 (99.43%) | n/a | 4.4663 | 0.0236 | 94.98% |
| `--fp8-gdp --bf16-lm-head --kv fp8 --spec mtp` | 173/174 (99.43%) | 80/80 (100.0%) | 4.5322 | 0.0234 | 94.98% |
| `--bf16-gdp --fp8-lm-head --kv fp8 --spec mtp` | 174/174 (100.0%) | n/a | 4.4654 | 0.0245 | 93.65% |
| **`--fp8-gdp --fp8-lm-head --kv fp8 --spec mtp` (greedy)** | **173/174 (99.43%)** | **80/80 (100.0%)** | **4.5535** | **0.0245** | **93.65%** |
| **`--fp8-gdp --fp8-lm-head` + MTP (`t=1.0, min_p=0.005`, unseeded)** | **174/174 (100.0%)** | n/a | n/a | n/a | n/a |
| `--fp8-gdp --fp8-lm-head` + no MTP (`t=1.0, min_p=0.005`, unseeded) | 174/174 (100.0%) | n/a | n/a | n/a | n/a |

Every tested configuration scored 12/12 on 4K to 48K Sparse DSA needle retrieval, 12/12 on Pixtral vision, 20/20 on tool calling, and 20/20 on strict `json_schema`.

## Quick start

### 1. Download the checkpoint

```bash
chmod +x scripts/download_mistral5_nano.sh
./scripts/download_mistral5_nano.sh ~/models/NemoChonk-Nano-95B-A7B-Preview
```

For TP=2, place the checkpoint at the same path on both Sparks.

### 2. Build

On DGX Spark (`sm_121a`, CUDA >= 13.0):

```bash
cmake --preset spark-dev
cmake --build --preset spark-dev -j
```

On RTX 5090 / RTX PRO 6000 (`sm_120a`, CUDA >= 13.0):

```bash
cmake --preset dev
cmake --build --preset dev -j
```

CPU-only frontend, request translation and scheduler tests (macOS or Linux without CUDA):

```bash
cmake --preset cpu-dev
cmake --build --preset cpu-dev -j
ctest --preset cpu-dev --output-on-failure
```

### 3. Run tests

```bash
CHONKENGINE_TEST_TEKKEN=~/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json \
  ctest --preset spark-dev --output-on-failure
```

This runs `mistral_frontend` (Tekken v15 tokenizer, chat encoder, reasoning/tool parser, thinking-safe JSON schema matcher), `serve_translate` (OpenAI request translation; `tool_choice: "none"` renders the same prompt as `"auto"` and returns no tool call), `radix_scheduler` (TinyLFU radix cache and continuous batching), `comm_cpu`, and `superkernels` (GPU verification of Blackwell `mxf8f6f4` MMA, WideRes, MXFP8 linear, MXFP4 MoE, GDP prefill/decode/verify+fold, and DSA sparse MQA).

### 4. Serve on dual DGX Sparks (TP=2, 1M context)

Rank 0 (`spark-1`):

```bash
./build/apps/chonkengine-serve \
  --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview \
  --model-id mistral-5-nano \
  --ctx 1048576 --prefill-chunk 2048 --checkpoint-interval 2048 --max-running 32 \
  --tp-size 2 --tp-rank 0 --tp-master 192.168.100.10 --tp-port 29550 \
  --tp-rail-a rocep1s0f0 --tp-rail-b roceP2p1s0f0 --tp-gid 3 \
  --host 0.0.0.0 --port 8002
```

Rank 1 (`spark-2`):

```bash
./build/apps/chonkengine-serve \
  --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 1048576 --prefill-chunk 2048 --checkpoint-interval 2048 --max-running 32 \
  --tp-size 2 --tp-rank 1 --tp-master 192.168.100.10 --tp-port 29550 \
  --tp-rail-a rocep1s0f0 --tp-rail-b roceP2p1s0f0 --tp-gid 3
```

Verify all endpoints (streaming, reasoning, forced `tool_choice`, `tool_choice: "none"`, thinking-safe `json_schema`, Pixtral vision, sparse DSA needle, radix prefix cache, concurrent batching):

```bash
python3 scripts/e2e_verify.py --base-url http://127.0.0.1:8002
```

### 5. Single-GPU CLI (TP=1)

```bash
./build/apps/chonkengine \
  --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 65536 --reasoning-effort low --stats \
  --prompt "Explain Gated DeltaProduct linear attention concisely."
```

## License and attribution

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
