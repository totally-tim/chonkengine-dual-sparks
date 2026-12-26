# Architecture

How the engine runs Mistral 5 Nano. For setup and speed, see the [README](../README.md).

## Weight formats

| Weights | In the checkpoint | Read by decode steps of up to 8 tokens | Read by wider steps and prefill |
|---|---|---|---|
| Routed experts | MXFP4 | MXFP4 | MXFP4 |
| GDP `wqkv_gate` | BF16 | 5-bit Q5, block 32 | MXFP8 |
| Output head (`output.weight`) | BF16 | Screened 6-bit split-plane (`Q6Split`), block 32 | MXFP8 |
| GDP `wo` | BF16 | MXFP8 | MXFP8 |
| Dense FFN, shared experts, DSA | MXFP8 | MXFP8 | MXFP8 |

The 5-bit Q5 GDP copies and screened 6-bit split-plane output head cut narrow-step memory traffic
while holding mean KL below 0.0050 against BF16 across short and 40K-token contexts. The groups
that ship in MXFP8 stay there, because re-quantizing them only adds error. The draft head and the
dense MTP weights read 4-bit NVFP4 copies: they only propose tokens, and the full model checks
every one.

## Components

- **40-block / 72-sublayer hybrid trunk**:
  - **3-stream BF16 Wide Residual** (`num_residuals = 3`, `dim = 3072`, `max_forget = 0.1`) with fused TP=2 RoCEv2 `AllReduce + WideRes write + dual-branch read + RMSNorm + optional MXFP8 pre-quantization` across all 76 trunk collective boundaries (overlapping `X` and `norm_w` preloads with RDMA RTT for `T <= 8`).
  - **32 Gated DeltaProduct (GDP) linear attention layers** (`24` Q/K/V heads, `k_dim = 128`, `v_dim = 64`, `num_householder = 3`, causal `conv1d` width 4, Mamba2 `RMSNorm(x * silu(z))`) with 2D-parallel `conv1d` + 2-stage L2-panelized (`512`-tok on GB10) pipelined chunked WY BF16 Tensor Core prefill (`m16n8k16` for `T >= 32`), 96-CTA single-warp zero-barrier register-resident FP32 state `S[64][128]` with bank-conflict-free `s_qk` swizzle (`j ^ (j >> 3)`) for decode, verify, and fold, and BF16 radix checkpoints (`7.55 MiB/slot/rank` at TP=2, preserving each slot's last hidden vector for MTP cache hits).
  - **8 NoPE Sparse MQA (DSA) attention layers** (`16` Q heads, `1` KV head, `head_dim = 256`, `top_k = 2048`) with a 64x64 FP8 Tensor Core Lightning Indexer (`m16n8k32`, 3 blocks/SM, GB10 16 MiB L2-capped aligned slabs) + 12-bit compacted exact ordered radix top-K, 3-block/SM BF16 Tensor Core prefill attention (reused 8 KiB K buffer, dense TP=2 query pairing, pipelined sparse gathers, and two-part BF16 probability residuals), 4-key double-buffered split-K decode attention, and paged `fp8_ds_mla` KV cache (`528 B/tok/layer`, about 6.75 GB for a full 1,048,576-token context across 8 trunk layers plus 1 MTP layer).
  - **28 Shortcut Latent MXFP4 MoE layers** (`512` routed experts, `top_k = 10`, `latent = 768`, `inter = 4096`, sharded to `2048/rank` at TP=2, `routed_scale = 3.16`, Clamped Squared-ReLU) and **4 Dense Clamped Squared-ReLU FFNs**.
  - **Blackwell `sm_120a`/`sm_121a` microscaling Tensor Cores**: 2/3-stage `cp.async` XOR-swizzled `ldmatrix_x4` `mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.{e4m3.e4m3,e4m3.e2m1}.f32.ue8m0` for OCP MXFP8 dense GEMM (barrier-free register-B `small_m` for `T=9..32`, `BM=64/128, BN=128` GroupN=4 L2-swizzled prefill) and W4A8 MXFP4 expert-grouped MoE prefill (`TileM=64, TileN=128` up with 4-shuffle register-direct MXFP8 quant + `TileN=64` down), plus packed-HFMA2 FP16-activation MoE decode (`T <= 24`, pre-issued `w1` bursts, bank-conflict-free staging, 32-bit ordered routing, `52–64` regs/thread) and PDL-preloaded wave-balanced MXFP8 decode GEMV.
  - **Packed Shortcut-MoE + Mixer RoCEv2 AllReduce**: combines the `3072`-element mixer partial and `768`-element MoE latent partial into one `3840`-element fused RDMA AllReduce across all 28 MoE blocks and MTP (with early 12 MiB mixer publish overlapping dual-rail RoCEv2 behind MoE prefill on `T > 136`, suppressed unused BF16 post-mixer stores on prequantized MXFP8 FFNs, fused TP=2 MTP `AllReduce + RMSNorm / AddRMSNorm`, and GB10 `head_verify_topk`), removing 29 RDMA barriers per step and overlapping routed MoE with mixer work on `aux_stream` for `T <= 16`.
- **Built-in MTP, optional overlay, and suffix-automaton lookup**: CUDA-graphed 1 to 5 depth MTP drafting (`kMtpDrafts = 5`, adaptive depth 1 to 3 under `--spec auto`) for both single-user (`B=1`) and batched (`B=2..32`) decoding including batched first drafts after packed prefill (`mtp_layers.0`, BF16 KV cache), with optional fine-tuned safetensors overlays (`--mtp-overlay` / `CHONKENGINE_MTP_OVERLAY`, supporting both pure MTP weights and EAGLE-3 `L12/L26/L39` fusion), frequency-ranked 32K FR-Spec draft shortlists (`CHONKENGINE_MTP_ID_MAP` or embedded `mtp_id_map` tensor), opt-in speculative tree verification (`CHONKENGINE_SPEC_TREE`), exact greedy and lossless rejection-sampling verification (`temperature > 0`, `top_p`, `min_p = 0.005`), and suffix-automaton (SAM) prompt lookup.
- **30-layer Pixtral Vision Encoder**: CUDA ViT (`2048` hidden, `16` heads, `6144` SwiGLU, interleaved complex 2D RoPE, channel-major 2x2 patch merger, GeLU-tanh projector), TP=2 sharded (`~1.67 GB/rank`), ~24 ms encode time on 224x224 images.
- **Tekken v15 and Mistral v15 wire protocol**: BPE tokenizer verified against `mistral-common==2.0.0rc1`, `[SYSTEM_PROMPT]` / `[AVAILABLE_TOOLS]` / `[MODEL_SETTINGS]` / `[INST]` / `[THINK]`..`[/THINK]` / `[TOOL_CALLS]..[ARGS]` formatting, `reasoning_effort` (`low`, `high`, `max`), forced `tool_choice`, and thinking-safe `json_schema` and `json_object` logit bitmasking.
- **Continuous batching and TinyLFU Radix Prefix Cache**: up to 32 concurrent requests, chunked (`4096` cold / `2048` standard / `512` mixed with active decode, `256` at >= 4 active decoders) and packed multi-request prefill, TP=2-negotiated KV and BF16 GDP checkpoint pools (auto-sizing up to `4,194,304` KV tokens and `2,048` GDP checkpoints on dual 128 GB Sparks while holding >= 24 GiB headroom), CUDA graphs across `(B, T, max_keys)` buckets up to 1M, and OpenAI + SGLang HTTP endpoints (`/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`, `/get_server_info`, `/get_load`, `/tokenize`).
