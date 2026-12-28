# Architecture

How the engine runs Mistral 5 Nano. For setup and speed, see the [README](../README.md).

## Weight formats

| Weights | In the checkpoint | Read by decode steps (`T <= 32`) | Read by prefill (`T > 32`) |
|---|---|---|---|
| Routed experts | MXFP4 | MXFP4 (`up`), 8-bit Q8 (`down`) | MXFP4 (`W4A8`) |
| GDP `wqkv_gate` | BF16 | 5-bit Q5, block 32 | MXFP8 |
| Output head (`output.weight`) | BF16 | Screened 6-bit split-plane (`Q6Split`), block 32 (`T <= 8`) | MXFP8 |
| GDP `wo`, Dense FFN, shared experts, DSA | BF16 / MXFP8 | 6-bit OCP MXFP6 (`E2M3`) | MXFP8 |
| MTP layer and draft head | BF16 / MXFP8 | 4-bit NVFP4 (`FourOverSix` block 16) | n/a |

The 5-bit Q5 GDP copies, 6-bit MXFP6 `E2M3` dense copies, 8-bit Q8 MoE `down_proj`, and screened 6-bit output head cut decode memory traffic while holding mean KL at 0.0053 to 0.0056 against BF16 across short and 40K-token contexts. The draft head and dense MTP weights read 4-bit NVFP4 copies by default (`CHONKENGINE_NVFP4_46=1`): they only propose tokens, and the full model verifies every token with 0 KL drift. Token embeddings live in device memory (`embed_host=0 GB`).

## Components

- **40-block / 72-sublayer hybrid trunk**:
  - **3-stream BF16 Wide Residual** (`num_residuals = 3`, `dim = 3072`, `max_forget = 0.1`) with fused TP=2 RoCEv2 `AllReduce + WideRes write + dual-branch read + RMSNorm + optional MXFP8 pre-quantization` across all 76 trunk collective boundaries.
  - **32 Gated DeltaProduct (GDP) linear attention layers** (`24` Q/K/V heads, `k_dim = 128`, `v_dim = 64`, `num_householder = 3`, causal `conv1d` width 4, Mamba2 `RMSNorm(x * silu(z))`) with persistent 16-chunk L2 ring scan (`discard.global.L2` on consumed state) + chunked WY BF16 Tensor Core prefill, 96-CTA super-fused `conv + recurrence + norm` and 1-launch tree fold for decode and speculative tree verification, and BF16 radix checkpoints (`7.55 MiB/slot/rank` at TP=2).
  - **8 NoPE Sparse MQA (DSA) attention layers** (`16` Q heads, `1` KV head, `head_dim = 256`, `top_k = 2048`) with a 48 KiB 2-CTA/SM FP8 Tensor Core Lightning Indexer (`m16n8k32`, GB10 16 MiB L2-capped slabs) + L2-aware streaming `k_fp8` decode + zero-copy 16K-seed filtered selection (`T <= 16`) + 3-slot ping-pong sharded top-K, double-buffered raw-FP8 SMEM prefill attention, warp-independent tree-masked decode attention (`splits=48/24` for `T=1/2`), and paged `fp8_ds_mla` KV cache (`528 B/tok/layer`, about 6.75 GB for 1,048,576 tokens across 8 trunk layers plus 1 MTP layer).
  - **28 Shortcut Latent MXFP4 MoE layers** (`512` routed experts, `top_k = 10`, `latent = 768`, `inter = 4096`, sharded to `2048/rank` at TP=2, `routed_scale = 3.16`, Clamped Squared-ReLU) and **4 Dense Clamped Squared-ReLU FFNs**.
  - **Blackwell `sm_120a`/`sm_121a` microscaling Tensor Cores and Blood PTX cubins**: 58 embedded Blood-generated PTX 8.8 cubins (`blood/ptxgen`, 0 spills, CUDA-Graph + PDL) handle narrow decode GEMVs (`T <= 8`) across `q5`, `q6_hi3`, `e2m3`, `nvfp4`, and `mxfp8`; register-direct zero-SMEM `E2M3` W6A8 `QMMA.SF` handles `T >= 9`; 96-CTA reverse-ordered Stream-K MXFP8 and multi-tier W4A8 MoE prefill (`512t` tier scan, `LDG.128` Hot W1, `cold_nz_mask` `SparseDown`, `discard.global.L2` on dead `act_q`) handle prefill.
  - **Packed Shortcut-MoE + Mixer RoCEv2 AllReduce**: dual-rail ConnectX-7 RoCEv2 driven by the zero-allocation Blood `mlx5dv` proxy (`blood/rdma_proxy`, `@budget(max_heap_allocs: 0)`), combining the `3072`-element mixer partial and `768`-element MoE latent partial into one `3840`-element AllReduce across all 28 MoE blocks and MTP.
- **Built-in MTP, optional overlay, and sharded suffix-automaton lookup**: CUDA 13.0 conditional 1-graph verify + MTP drafting (`kMtpDrafts = 5`, adaptive depth 1 to 3 under `--spec auto`, batched `B >= 2` conditional early exit, default `B=1` tree `MAX_M=4` / `MAX_TEMP=0.35`), optional fine-tuned safetensors overlays (`--mtp-overlay` / `CHONKENGINE_MTP_OVERLAY`, pure MTP or EAGLE-3 fusion, with embedded 32K `mtp_id_map`), exact greedy and lossless rejection-sampling verification (`temperature > 0`, `top_p`, `min_p = 0.005`), and async prefill-overlapped 4x256K sharded SAM lookup with cross-request corpus and EV-gated SAM+MTP grafting.
- **30-layer Pixtral Vision Encoder**: CUDA ViT (`2048` hidden, `16` heads, `6144` SwiGLU, interleaved complex 2D RoPE, channel-major 2x2 patch merger, GeLU-tanh projector), TP=2 sharded (`~1.67 GB/rank`), ~24 ms encode time on 224x224 images.
- **Tekken v15, Blood host acceleration, and Mistral v15 wire protocol**: 12-thread mixed-UTF8 Tekken BPE (`blood/host_accel`), strict RFC-8259 zero-copy streaming chat JSON parser, `[SYSTEM_PROMPT]` / `[AVAILABLE_TOOLS]` / `[MODEL_SETTINGS]` / `[INST]` / `[THINK]`..`[/THINK]` / `[TOOL_CALLS]..[ARGS]` formatting, `reasoning_effort` (`none`, `low`, `medium`, `high`, `max`), forced `tool_choice`, and thinking-safe `json_schema` and `json_object` logit bitmasking.
- **Continuous batching and TinyLFU Radix Prefix Cache**: up to 32 concurrent requests, ITL-deadline adaptive prefill slicing (`17 ms` target with active decoders, `4096` solo chunks), TP=2-negotiated KV and BF16 GDP checkpoint pools (auto-sizing up to `4,194,304` KV tokens and `2,048` GDP checkpoints on dual 128 GB Sparks while holding >= 24 GiB headroom), CUDA graphs across `(B, T, max_keys)` buckets up to 1M, and OpenAI + SGLang HTTP endpoints (`/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`, `/get_server_info`, `/get_load`, `/tokenize`).
