# ComputeEval Domain Map

705 problems across 19 groups, as of release 2026.3. Groups marked ★ make up the 2026.3 [default
selection](README.md#default-selection) (139 problems); the rest remain in the release and run on request.

---

## What We Cover

### CUDA C++ (642 problems)

#### API groups (528 problems)

| Group | Problems | Covers |
|-------|----------|--------|
| `cuda-runtime` | 29 | Kernel launch, memory management, streams, events, CUDA Graphs, cluster launch, occupancy |
| `cuda-kernels` | 114 | Shared memory, warp intrinsics, reductions, scans, stencils, tensor cores, cooperative groups |
| `cccl` | 80 | Thrust, CUB, libcu++ |
| `cublas` | 81 | BLAS levels 1–3, extensions, applications |
| `mathlibs` | 101 | cuSPARSE, cuSOLVER, cuFFT, cuRAND |
| `cudnn` | 113 | Convolutions, attention, matmul, normalization via cuDNN Graph API |
| `cutlass` ★ | 10 | CUTLASS templates, collectives, schedulers, epilogues, and integration patterns |

#### Task families (114 problems)

Applied GPU engineering, first in 2026.3: each problem is a full job from its field, free to use any CUDA
API that serves it, with a required speedup over a reference implementation. All need a GPU with compute
capability 10.0 or newer; speed targets are calibrated on the NVIDIA RTX PRO 6000 Blackwell Server Edition.

| Group | Problems | Covers |
|-------|----------|--------|
| `llm` ★ | 23 | Language-model serving, decoding, sampling, KV cache, adapters, tokenizers |
| `deep-learning` ★ | 17 | Neural-network training pieces: losses, layers, optimizers |
| `audio` ★ | 12 | Speech, audio, and array signal processing |
| `data-graphs` ★ | 11 | Graph analytics, database-style aggregation and joins, geospatial |
| `hpc` ★ | 11 | Scientific and numerical simulation: physics, imaging, chemistry, quantum |
| `classic-ml` ★ | 10 | Clustering, trees, Gaussian processes, MCMC, filters, statistics |
| `recsys` ★ | 9 | Recommendation, ranking, ads, and retrieval |
| `vision-robotics` ★ | 9 | Vision, point clouds, ray tracing, perception, collision, dynamics |
| `bio` ★ | 8 | Genomics, sequence search, and protein work |
| `security` ★ | 4 | Cryptography, and rule or pattern matching for security alerts |

### CUDA Python (63 problems)

| Group | Problems | Covers |
|-------|----------|--------|
| `cutile` | 48 | Tile-based kernels: matmul, attention, normalization, element-wise ops (SM 10.0+) |
| `cute-dsl` ★ | 15 | CuTe DSL layouts, tensors, copy/MMA atoms, pipelines, and custom kernels |

The API groups are mostly **generation** problems — write a function or kernel from a specification —
and the `cutlass` and `cute-dsl` groups add 14 **repair** problems: fix a defective or under-performing
implementation. Most task-family problems are **optimization** problems: given a correct starter
implementation, make it faster.

---

## What We Don't Cover

### Domains

NVIDIA technologies not yet in ComputeEval.

**Libraries**

| Domain | One-liner |
|--------|-----------|
| cuBLASLt | Lightweight matmul API with epilogue fusion and algorithm selection |
| cuTENSOR | Tensor contractions, reductions, element-wise ops |
| cuBLASDx / cuFFTDx | Device-side BLAS and FFT (inside your own kernels) |
| cuSPARSELt | 2:4 structured sparsity for Ampere+ |
| cuDSS | Direct sparse solver |
| cuCollections | GPU hash maps and concurrent data structures |
| TensorRT | Network definition, plugins, ONNX import, quantization |
| Transformer Engine | FP8/FP4 GEMMs, delayed scaling, fused attention |
| Video Codec SDK | Hardware-accelerated video encode and decode |
| nvJPEG / NPP | Image and signal processing |
| nvCOMP | GPU compression (LZ4, Snappy, zstd) |
| OptiX | Ray tracing with RT cores |
| cuQuantum / cuPQC | Quantum circuit simulation, post-quantum cryptography |
| RAPIDS | cuDF, cuML, cuGraph, cuVS — GPU-accelerated data science |

**CUDA programming model**

| Domain | One-liner |
|--------|-----------|
| Tensor Memory Accelerator | Hopper+ async bulk copy engine |
| Virtual memory management | cuMemCreate / cuMemMap — fine-grained memory control |
| CUDA Math API | Device-side intrinsics and special functions |

**Multi-GPU & communication**

| Domain | One-liner |
|--------|-----------|
| NCCL | Collective and point-to-point communication |
| NVSHMEM | GPU-initiated communication (partitioned global address space) |
| GPUDirect | Direct GPU-to-NIC and GPU-to-storage transfers |
| CUDA-Aware MPI | GPU buffers in MPI calls |

**Python GPU programming**

| Domain | One-liner |
|--------|-----------|
| Triton | GPU kernel language with automatic optimization |
| CuPy | GPU arrays, custom kernels, array protocols |
| PyTorch CUDA extensions | Custom ops, cpp_extension, custom autograd |
| Numba CUDA | JIT-compiled CUDA kernels in Python |
| Warp | Differentiable GPU programming |
| JAX custom kernels | Pallas, custom_call, XLA integration |

### Problem shapes

| Shape | Description |
|-------|-------------|
| Translation | Given working code, port it to a different API, language, or architecture |
