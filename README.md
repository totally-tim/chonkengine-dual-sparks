# chonkengine-dual-sparks

Custom C++20/CUDA inference engine for **Mistral 5 Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), built specifically for **two NVIDIA DGX Sparks (GB10, `sm_121a`) over dual-rail RoCEv2 (TP=2)** and single Blackwell GPUs (`sm_121a` / `sm_120a`, TP=1).

Based on [`qwengine-dual-sparks`](https://github.com/totally-tim/qwengine-dual-sparks) and [`cinference`](https://github.com/satellitedown/cinference).

## What It Runs

Full V1 support for `mistralai/NemoChonk-Nano-95B-A7B-Preview` directly from the official consolidated Hugging Face safetensors checkpoint (zero offline conversion step):

- **40-block / 72-sublayer hybrid trunk**:
  - **3-stream BF16 Wide Residual** (`num_residuals = 3`, `dim = 3072`, `max_forget = 0.1`) with fused write + dual-branch read + RMSNorm kernels.
  - **32 Gated DeltaProduct (GDP) linear attention layers** (`24` Q/K/V heads, `k_dim = 128`, `v_dim = 64`, `num_householder = 3`, causal `conv1d` width 4, Mamba2 `RMSNorm(x * silu(z))`) with register-resident FP32 state `S[64][128]` (bit-exact across prefill, decode, verify, and fold) and BF16 radix checkpoints (`6.94 MiB/slot/rank` at TP=2).
  - **8 NoPE Sparse MQA (DSA) attention layers** (`16` Q heads, `1` KV head, `head_dim = 256`, `top_k = 2048`) with per-token FP8 Lightning Indexer and paged `fp8_ds_mla` KV cache (`528 B/tok/layer` — a full **1,048,576-token** context uses ~6.75 GB across all 8 trunk + 1 MTP layers).
  - **28 Shortcut Latent MXFP4 MoE layers** (`512` routed experts, `top_k = 10`, `latent = 768`, `inter = 4096 -> 2048/rank` at TP=2, `routed_scale = 3.16`, Clamped Squared-ReLU) + **4 Dense Clamped Squared-ReLU FFNs**.
  - **Native Blackwell `sm_120a`/`sm_121a` microscaling Tensor Cores**: hardware `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.{e4m3.e4m3,e4m3.e2m1}.f32.ue8m0` for OCP MXFP8 dense GEMM and W4A8 MXFP4 expert-grouped MoE prefill, plus coalesced 512B-burst MXFP8 decode GEMV.
  - **Packed Shortcut-MoE + Mixer RoCEv2 AllReduce**: merges the `3072`-dim mixer partial and `768`-dim MoE latent partial into one `3840`-element RDMA AllReduce across all 28 MoE blocks + MTP (eliminating 29 RDMA barriers per step).
- **Built-in 3-token MTP + Prompt Lookup speculation**: CUDA-graphed 3-depth MTP drafting (`mtp_layers.0`, BF16 KV cache) with exact greedy and lossless Leviathan verification (`temperature > 0`, `top_p`, `min_p = 0.005`), plus n-gram prompt lookup.
- **30-layer Pixtral Vision Encoder**: native CUDA ViT (`2048` hidden, `16` heads, `6144` SwiGLU, interleaved complex 2D RoPE, channel-major 2x2 patch merger, GeLU-tanh projector), TP=2 sharded (`~1.67 GB/rank`), ~24 ms encode time on 224x224 images.
- **Tekken v15 + Mistral v15 wire protocol**: exact BPE tokenizer verified against `mistral-common==2.0.0rc1`, `[SYSTEM_PROMPT]` / `[AVAILABLE_TOOLS]` / `[MODEL_SETTINGS]` / `[INST]` / `[THINK]`..`[/THINK]` / `[TOOL_CALLS]..[ARGS]` formatting, `reasoning_effort` (`low` / `high` / `max`), forced `tool_choice`, and thinking-safe `json_schema` / `json_object` logit bitmasking.
- **Continuous batching & TinyLFU Radix Prefix Cache**: up to 32 concurrent requests, chunked + packed multi-request prefill, paged KV + BF16 GDP checkpointing, CUDA graphs across `(B, T)` buckets, and OpenAI + SGLang HTTP endpoints (`/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`, `/get_server_info`, `/get_load`, `/tokenize`).

## Precision Modes

By default, chonkengine loads **checkpoint-exact** dtypes:
- Routed experts: native OCP **MXFP4** (`E2M1` + `UE8M0`).
- Scaled dense projections (DSA QKV/O, indexer `wq_b`, dense FFNs, shared experts, `mtp_linear`): OCP **MXFP8** using the checkpoint's `qscale_weight`.
- Unscaled GDP projections (`3.95 GB`), latent projections, and `lm_head` (`1.61 GB`): **BF16**.

Two opt-in flags quantize the remaining unscaled BF16 projections to OCP MXFP8 on GPU at load time for faster decode and smaller VRAM:
- `--fp8-gdp`: quantize the 32 GDP layers' `wqkv_gate` and `wo` projections to OCP MXFP8.
- `--fp8-lm-head`: quantize `output.weight` (`lm_head`) to OCP MXFP8.
- `--dense bf16`: validation mode keeping all dense weights in BF16.

## Measured Performance (Dual NVIDIA DGX Spark GB10, CUDA 13.0.88)

Measured directly on two NVIDIA DGX Sparks (`sm_121a`, 121 GiB unified memory each, connected via dual-rail ConnectX-7 RoCEv2, `chonkengine-profile` with 1,024-token prompt and `chonkengine-serve` live HTTP):

| Configuration | TP | Batch | Step Latency | Throughput | Notes |
|---|---:|---:|---:|---:|---|
| Checkpoint-exact BF16 GDP/head, no MTP | 1 | 1 | 38.38 ms | **26.05 tok/s** | 55.1 GB VRAM, 8.6 s load |
| Checkpoint-exact BF16 GDP/head, 3-tok MTP | 1 | 1 | 74.58 ms | **48.61 tok/s** | 3.62 tok/step |
| `--fp8-gdp --fp8-lm-head`, no MTP | 1 | 1 | 26.26 ms | **38.08 tok/s** | 52.4 GB VRAM, 6.4 s load |
| Checkpoint-exact BF16 GDP/head, no MTP | 2 | 1 | 21.18 ms | **47.21 tok/s** | **1.81x TP=2 scaling**, 3.5 s load |
| Checkpoint-exact BF16 GDP/head, 3-tok MTP | 2 | 1 | 40.11 ms | **90.38 tok/s** | **1.86x TP=2 scaling**, 3.62 tok/step |
| `--fp8-gdp --fp8-lm-head`, no MTP | 2 | 1 | 15.58 ms | **64.19 tok/s** | 26.4 GB weights/rank, 3.4 s load |
| `--fp8-gdp --fp8-lm-head`, 3-tok MTP | 2 | 1 | 29.91 ms | **90–104 tok/s** | 23.0 ms T=4 trunk + 6.9 ms graphed 3-tok MTP |
| `--fp8-gdp --fp8-lm-head`, no MTP | 2 | 4 | 21.77 ms | **183.75 tok/s** | 45.94 tok/s/user, prefill 1,889 tok/s |
| `--fp8-gdp --fp8-lm-head`, no MTP | 2 | 8 | 31.48 ms | **254.12 tok/s** | 31.76 tok/s/user, prefill 1,979 tok/s |
| Live HTTP `chonkengine-serve` (`--ctx 1048576`) | 2 | 1 | — | **91.2 tok/s** | 2.1M KV pool + 1,024 GDP ckpts + Pixtral-30L (47.3 GiB/rank, 6.1 s boot) |

## Quick Start

### 1. Download the checkpoint

```bash
chmod +x scripts/download_mistral5_nano.sh
./scripts/download_mistral5_nano.sh ~/models/NemoChonk-Nano-95B-A7B-Preview
```

For TP=2, copy or download the checkpoint on both Sparks.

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

CPU-only frontend & scheduler tests (macOS or Linux without CUDA):
```bash
cmake --preset cpu-dev
cmake --build --preset cpu-dev -j
ctest --preset cpu-dev --output-on-failure
```

### 3. Run Tests

```bash
CHONKENGINE_TEST_TEKKEN=~/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json \
  ctest --preset spark-dev --output-on-failure
```

Runs `mistral_frontend` (Tekken v15 tokenizer, chat encoder, reasoning/tool parser, thinking-safe JSON schema matcher), `radix_scheduler` (TinyLFU radix cache & continuous batching), `comm_cpu`, and `superkernels` (bit-exact GPU verification of native Blackwell `mxf8f6f4` MMA, WideRes, MXFP8 linear, MXFP4 MoE, GDP prefill/decode/verify+fold, and DSA sparse MQA).

### 4. Serve on Dual DGX Sparks (TP=2, 1M Context)

**Rank 0 (`spark-1`):**
```bash
./build/apps/chonkengine-serve \
  --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview \
  --model-id mistral-5-nano \
  --ctx 1048576 --prefill-chunk 2048 --checkpoint-interval 2048 --max-running 32 \
  --fp8-gdp --fp8-lm-head \
  --tp-size 2 --tp-rank 0 --tp-master 192.168.100.10 --tp-port 29550 \
  --tp-rail-a rocep1s0f0 --tp-rail-b roceP2p1s0f0 --tp-gid 3 \
  --host 0.0.0.0 --port 8002
```

**Rank 1 (`spark-2`):**
```bash
./build/apps/chonkengine-serve \
  --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 1048576 --prefill-chunk 2048 --checkpoint-interval 2048 --max-running 32 \
  --fp8-gdp --fp8-lm-head \
  --tp-size 2 --tp-rank 1 --tp-master 192.168.100.10 --tp-port 29550 \
  --tp-rail-a rocep1s0f0 --tp-rail-b roceP2p1s0f0 --tp-gid 3
```

Verify all endpoints (streaming, reasoning, forced `tool_choice`, thinking-safe `json_schema`, Pixtral vision, sparse DSA needle, radix prefix cache, concurrent batching):
```bash
python3 scripts/e2e_verify.py --base-url http://127.0.0.1:8002
```

### 5. Single-GPU CLI (TP=1)

```bash
./build/apps/chonkengine \
  --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 65536 --fp8-gdp --fp8-lm-head --reasoning-effort low --stats \
  --prompt "Explain Gated DeltaProduct linear attention concisely."
```

## License & Attribution

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
