# Blood components

Five [Blood](https://github.com/anomalyco/blood) v0.0.24 packages accelerate GPU code generation, dual-rail ConnectX-7 RDMA transport, host text/bitmask preprocessing, and CUDA Driver API execution in `chonkengine-dual-sparks`.

## Packages

| Package | Role | Output / integration |
|---|---|---|
| `blood/ptxgen` | Blackwell PTX 8.8 emitter and `ptxas` bundle builder | Generates `src/kernels/linear/blood_ptx_kernels.{h,cpp}` (`sm_121a`, `sm_120a`, or dual-arch cubins, 0 spills, CUDA-Graph + PDL) |
| `blood/nvptx` | Blood-to-NVPTX compiler (`blood --emit ir` -> `opt-19` -> `llc-19` -> `ptxas`) | Standalone CLI (`blood-nvptx`) compiling Blood kernel modules to `sm_121a` cubins |
| `blood/rdma_proxy` | Zero-allocation direct-WQE `mlx5dv` dual-rail RDMA proxy and 64-slot fast control channel | Static library `libblood_rdma_proxy.a` (`--rt-prefix chonk_rdma`, `@budget(max_heap_allocs: 0)`), linked into `chonkengine_comm` |
| `blood/host_accel` | Host SIMD/word-level `CompactBitmask`, `HeadTiles::select`, Tekken BPE, and Suffix Automaton | Static library `libchonk_blood.a` (`--rt-prefix chonk_host`), linked into `chonkengine_text` and `chonkengine_kernels_head` |
| `blood/driver` | Direct `libcuda.so` Driver API and CUDA Graph runner | Standalone CLI (`chonk-blood-driver`) with zero C++ dependencies |

## Building

CMake auto-detects `blood` on `PATH` or in `~/.blood/bin` and builds `libblood_rdma_proxy.a` and `libchonk_blood.a` automatically. Both archives use distinct `--rt-prefix` namespaces (`chonk_rdma` and `chonk_host`) so they co-link cleanly into `chonkengine-serve`.

To build without Blood (using the C++ fallback paths for host text/bitmask and `mlx5dv` RDMA):

```bash
cmake --preset spark -DCHONKENGINE_USE_BLOOD=OFF
cmake --build --preset spark -j
```

Embedded Blood PTX cubins in `src/kernels/linear/blood_ptx_kernels.{h,cpp}` require only the CUDA Driver API at runtime (`CHONKENGINE_BLOOD_PTX=0` disables dispatch and falls back to `nvcc` kernels). To regenerate the bundle on a Blackwell host (pass `--arch sm_121a` for DGX Spark, `--arch sm_120a` for RTX PRO 6000 / 5090, or `--arch all` to embed both architectures with runtime CC dispatch):

```bash
cd blood/ptxgen
blood build blood_ptxgen --opt 3 -o blood-ptxgen
./blood-ptxgen --mode bundle --arch sm_121a --out-dir /tmp/blood_bundle --ptxas /usr/local/cuda/bin/ptxas
# Or embed sm_120a alongside sm_121a in a single bundle:
./blood-ptxgen --mode bundle --arch all --out-dir /tmp/blood_bundle --ptxas /usr/local/cuda/bin/ptxas
cp /tmp/blood_bundle/blood_ptx_kernels.{h,cpp} ../../src/kernels/linear/
```

## Testing and linting

```bash
for pkg in host_accel ptxgen nvptx driver; do
  (cd blood/$pkg && blood check && blood test && blood lint)
done
# On Linux (links csrc/mlx5_mmio.c):
(cd blood/rdma_proxy && blood check && blood test && blood lint)
```
