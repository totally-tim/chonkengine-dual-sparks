# chonkengine-dual-sparks

C++20 and CUDA inference engine for Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), targeting two NVIDIA DGX Sparks (GB10, `sm_121a`) over dual-rail RoCEv2 (TP=2) and single Blackwell GPUs (`sm_121a` or `sm_120a`, TP=1).

Based on [`qwengine-dual-sparks`](https://github.com/totally-tim/qwengine-dual-sparks) and [`cinference`](https://github.com/satellitedown/cinference).

## Architecture and features

`chonkengine` loads the official consolidated Hugging Face safetensors checkpoint for `mistralai/NemoChonk-Nano-95B-A7B-Preview` directly without an offline conversion step.

- **40-block / 72-sublayer hybrid trunk**:
  - **3-stream BF16 Wide Residual** (`num_residuals = 3`, `dim = 3072`, `max_forget = 0.1`) with fused write, dual-branch read, and RMSNorm kernels.
  - **32 Gated DeltaProduct (GDP) linear attention layers** (`24` Q/K/V heads, `k_dim = 128`, `v_dim = 64`, `num_householder = 3`, causal `conv1d` width 4, Mamba2 `RMSNorm(x * silu(z))`) with register-resident FP32 state `S[64][128]` (exact across prefill, decode, verify, and fold) and BF16 radix checkpoints (`6.94 MiB/slot/rank` at TP=2).
  - **8 NoPE Sparse MQA (DSA) attention layers** (`16` Q heads, `1` KV head, `head_dim = 256`, `top_k = 2048`) with a per-token FP8 Lightning Indexer and paged `fp8_ds_mla` KV cache (`528 B/tok/layer`, about 6.75 GB for a full 1,048,576-token context across 8 trunk layers plus 1 MTP layer).
  - **28 Shortcut Latent MXFP4 MoE layers** (`512` routed experts, `top_k = 10`, `latent = 768`, `inter = 4096`, sharded to `2048/rank` at TP=2, `routed_scale = 3.16`, Clamped Squared-ReLU) and **4 Dense Clamped Squared-ReLU FFNs**.
  - **Blackwell `sm_120a`/`sm_121a` microscaling Tensor Cores**: `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.{e4m3.e4m3,e4m3.e2m1}.f32.ue8m0` for OCP MXFP8 dense GEMM and W4A8 MXFP4 expert-grouped MoE prefill, plus coalesced 512B-burst MXFP8 decode GEMV.
  - **Packed Shortcut-MoE + Mixer RoCEv2 AllReduce**: combines the `3072`-element mixer partial and `768`-element MoE latent partial into one `3840`-element RDMA AllReduce across all 28 MoE blocks and MTP, removing 29 RDMA barriers per step.
- **Built-in 3-token MTP and prompt lookup**: CUDA-graphed 1 to 3 depth MTP drafting (`mtp_layers.0`, BF16 KV cache) with exact greedy and lossless rejection-sampling verification (`temperature > 0`, `top_p`, `min_p = 0.005`), plus n-gram prompt lookup.
- **30-layer Pixtral Vision Encoder**: CUDA ViT (`2048` hidden, `16` heads, `6144` SwiGLU, interleaved complex 2D RoPE, channel-major 2x2 patch merger, GeLU-tanh projector), TP=2 sharded (`~1.67 GB/rank`), ~24 ms encode time on 224x224 images.
- **Tekken v15 and Mistral v15 wire protocol**: BPE tokenizer verified against `mistral-common==2.0.0rc1`, `[SYSTEM_PROMPT]` / `[AVAILABLE_TOOLS]` / `[MODEL_SETTINGS]` / `[INST]` / `[THINK]`..`[/THINK]` / `[TOOL_CALLS]..[ARGS]` formatting, `reasoning_effort` (`low`, `high`, `max`), forced `tool_choice`, and thinking-safe `json_schema` and `json_object` logit bitmasking.
- **Continuous batching and TinyLFU Radix Prefix Cache**: up to 32 concurrent requests, chunked and packed multi-request prefill, paged KV and BF16 GDP checkpointing, CUDA graphs across `(B, T, max_keys)` buckets, and OpenAI + SGLang HTTP endpoints (`/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`, `/get_server_info`, `/get_load`, `/tokenize`).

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

### Live dual-Spark TP=2 throughput (`--ctx 1048576` + Pixtral-30L, CUDA 13.0.88)

Measured over live HTTP (`chonkengine-serve`) on two NVIDIA DGX Sparks (`sm_121a`, 121 GiB unified memory each, dual-rail ConnectX-7 RoCEv2, 47 GiB/rank total VRAM with 2.1M KV pool, 1,024 GDP checkpoints, and Pixtral-30L vision, 4 to 6 s load) on real Python, prose, and math prompts:

| Serving config (`--ctx 1048576`, `kv=fp8_ds_mla`) | `B=1` `t=0.0` | `B=1` `t=1.0, min_p=0.005` | `B=4` `t=1.0` | `B=8` `t=1.0` |
|---|---:|---:|---:|---:|
| BF16 GDP/head (`--bf16-gdp --bf16-lm-head`), MTP-3 | 60.3 tok/s | 61.0 tok/s | 133.0 (33.3/user) | 163.0 (20.4/user) |
| `--fp8-gdp --bf16-lm-head`, MTP-3 | 71.4 tok/s | 72.8 tok/s | 148.6 (37.2/user) | 169.4 (21.2/user) |
| `--bf16-gdp --fp8-lm-head`, MTP-3 | 76.4 tok/s | 77.1 tok/s | 154.9 (38.7/user) | 170.2 (21.3/user) |
| `--fp8-gdp --fp8-lm-head`, no MTP (`--spec none`) | 65.1 tok/s | 67.0 tok/s | 166.3 (41.6/user) | **249.8 (31.2/user)** |
| `--fp8-gdp --fp8-lm-head`, MTP-1 | 86.8 tok/s | 89.1 tok/s | **184.6 (46.2/user)** | 243.5 (30.4/user) |
| `--fp8-gdp --fp8-lm-head`, MTP-2 | 83.4 tok/s | 95.8 tok/s | 165.9 (41.5/user) | 222.2 (27.8/user) |
| `--fp8-gdp --fp8-lm-head`, MTP-3 | 88.0 tok/s | 91.8 tok/s | 159.3 (39.8/user) | 176.6 (22.1/user) |
| **Default (`--fp8-gdp --fp8-lm-head --spec auto`)** | **88.1 tok/s** | **97.5 tok/s** | **183.2 (45.8/user)** | **247.6 (31.0/user)** |

Microbenchmark peak throughput (`chonkengine-profile`, 1,024-token prompt, `--fp8-gdp --fp8-lm-head`, TP=2):

- Plain `B=1` `T=1` (`--no-mtp`): **69.70 tok/s** (`14.35 ms/step`, prefill `1,452 tok/s`).
- `B=1` MTP-3: **155.65 tok/s** (`24.25 ms/step`: `18.09 ms` T=4 trunk verify + `6.17 ms` CUDA-graphed 3-token MTP).
- `B=4` MTP-3: **276.71 tok/s** (`69.18 tok/s/user`, `41.92 ms/step`, prefill `1,902 tok/s`).
- `B=8` MTP-3: **456.99 tok/s** (`57.12 tok/s/user`, `50.77 ms/step`, prefill `1,978 tok/s`).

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

CPU-only frontend and scheduler tests (macOS or Linux without CUDA):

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

This runs `mistral_frontend` (Tekken v15 tokenizer, chat encoder, reasoning/tool parser, thinking-safe JSON schema matcher), `radix_scheduler` (TinyLFU radix cache and continuous batching), `comm_cpu`, and `superkernels` (GPU verification of Blackwell `mxf8f6f4` MMA, WideRes, MXFP8 linear, MXFP4 MoE, GDP prefill/decode/verify+fold, and DSA sparse MQA).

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

Verify all endpoints (streaming, reasoning, forced `tool_choice`, thinking-safe `json_schema`, Pixtral vision, sparse DSA needle, radix prefix cache, concurrent batching):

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
