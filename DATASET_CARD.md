# Dataset Card for ComputeEval

## Dataset Description

**ComputeEval** is a benchmark for evaluating LLM-generated CUDA code on **correctness** and **performance**. Each problem provides a self-contained programming challenge — spanning kernels, runtime APIs, memory management, parallel algorithms, GPU libraries, template/DSL kernel authoring, and applied GPU engineering in fields such as LLM serving, scientific computing, and genomics — with a held-out test harness for functional validation and optional performance benchmarks for measuring GPU execution time against a baseline.

This dataset is ready for commercial or non-commercial uses.

---

## Dataset Owner(s)

NVIDIA Corporation

---

## Dataset Creation Date

2025-04-02

---

## Versioning

**Current version:** 2026.3

**Previous Version(s):**

- [2026.2](https://huggingface.co/datasets/nvidia/compute-eval/viewer/2026-2): Extension to 591 problems
- [2026.1](https://huggingface.co/datasets/nvidia/compute-eval/viewer/2026-1): Extension to 566 problems
- [2025.3](https://huggingface.co/datasets/nvidia/compute-eval/viewer/2025-3): Extension to 405 problems
- [2025.2](https://huggingface.co/datasets/nvidia/compute-eval/viewer/2025-2): Extension to 231 problems
- [2025.1](https://huggingface.co/datasets/nvidia/compute-eval/viewer/2025-1): Initial set of 127 problems

Relationship to Previous Version(s): Extension - Adds new problems for coverage of applied GPU engineering domains: 114 problems in ten new groups. Every 2026.2 problem is kept, and a [default selection](#default-selection) of 139 problems (the new groups plus `cutlass` and `cute-dsl`) is introduced.

ComputeEval keeps every previous release available, so model progress can be tracked against a fixed problem set.

**Important:** We are committed to maintaining backward compatibility, but not bit-for-bit immutability. If we discover bugs in problems (e.g., unsolvable test cases, incorrect specifications), we reserve the right to fix them and republish the affected releases.

---

## License/Terms of Use

**GOVERNING TERMS: Use of this dataset is governed by the [NVIDIA Evaluation Dataset License Agreement](https://huggingface.co/datasets/nvidia/compute-eval/blob/main/LICENSE).** Apache 2.0 (evaluation harness code).

**SPDX-FileCopyrightText:** Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
**SPDX-License-Identifier:** LicenseRef-NVIDIA-Evaluation

The license permits use of the dataset **solely for evaluation and benchmarking of
AI models**. In particular:

- **No training:** The dataset may not be used for training AI models or machine
  learning algorithms (Section 3.1).
- **No redistribution:** The dataset may not be sold, sublicensed, distributed,
  or hosted (Section 3.2).
- **Results may be published:** You may publish or otherwise disclose evaluation
  and benchmarking results.

See the full [license text](https://huggingface.co/datasets/nvidia/compute-eval/blob/main/LICENSE) for details.

---

## Intended Usage

Researchers and developers evaluating the CUDA code generation capabilities of large language models. Use cases include benchmarking LLM correctness and performance on GPU programming tasks, comparing models across CUDA domains, and identifying areas for improvement in LLM training for systems programming.

---

## Dataset Characterization

**Data Collection Method**
- Hybrid: Manually-Collected, Synthetic — Problems were authored by NVIDIA engineers and in some cases generated or modified with assistance from frontier language models (OpenAI, Anthropic). All problems were reviewed and validated by human engineers.

**Labeling Method**
- Hybrid: Manually-Labeled, Synthetic — Test harnesses, build/test commands, and domain group assignments were authored by NVIDIA engineers. Difficulty ratings and tags were augmented with assistance from frontier language models. All labels were reviewed and validated by human engineers.

---

## Dataset Format

Text (structured JSONL).

Each release is published as a directory holding:

- **`metadata.json`** - Release version, creation timestamp, problem count, integrity hashes, and, from 2026.3, the release's default selection (`default_selection`: `{"version": 1, "groups": [...]}`)
- **`problems.jsonl`** - Every problem in the release, one JSON object per line

The current release is at `data/`; every release, the current one included, is also at `data/archive/<release>/`, so a release named by a user never changes when a newer one ships. A release that declares a default selection also has it in a `default/` subdirectory (`data/default/problems.jsonl`, `data/archive/<release>/default/problems.jsonl`), and `data/groups/<group>/problems.jsonl` holds each group of the current release. Each release is also tagged in the dataset's history (from 2026.3).

A config named after a release means what naming that release means to the evaluation harness: its default selection.

| Config | Contents |
|--------|----------|
| `default` | The current release's default selection |
| `all` | Every problem in the current release |
| `<release>` (e.g. `2026-3`) | That release's default selection — every problem, for releases before 2026.3 |
| `<release>-all` (e.g. `2026-3-all`) | Every problem in that release, for releases that declare a default selection |
| `<group>` (e.g. `llm`) | One group of the current release |

**Encoding:** UTF-8

---

## Dataset Quantification

- **Record Count:** 705 problems across 6 versioned releases (2025.1: 127, 2025.2: 231, 2025.3: 405, 2026.1: 566, 2026.2: 591, 2026.3: 705). The 2026.3 [default selection](#default-selection) is 139 of its problems
- **Feature Count:** 22 fields per problem (task_id, type, prompt, group, metadata, context_files, test_files, source_references, build_command, test_command, benchmark_command, base_image, timing_mode, baseline_solution, min_cuda_toolkit, compute_capability, requires_datacenter_gpu, min_gpu_memory_gib, timeout_seconds, required_speedup, date, schema_version)
- **Total Data Storage:** ~45 MB compressed across all releases (problems + baseline solutions), most of it input data bundled with 2026.3 problems

---

## Reference(s)

- [github.com/NVIDIA/compute-eval](https://github.com/NVIDIA/compute-eval)
- [huggingface.co/datasets/nvidia/compute-eval](https://huggingface.co/datasets/nvidia/compute-eval)
- [Engineering Diaries](docs/papers/README.md): periodic technical write-ups on what we've built, what we've learned, and where we're headed

---

## Ethical Considerations

NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. Developers should work with their internal developer teams to ensure this dataset meets requirements for the relevant industry and use case and addresses unforeseen product misuse.

Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://www.nvidia.com/en-us/support/submit-security-vulnerability/).

---

## Problem Groups

Problems are organized into **groups**. Each problem belongs to exactly one group, and never changes group once it has shipped in a release. Most groups name the CUDA API or library a problem exercises; from 2026.3, task-family groups hold applied problems.

### CUDA C++

| Group | Description |
|-------|-------------|
| `cuda-runtime` | Kernel launch, memory management, streams, events, CUDA Graphs, cluster launch, occupancy |
| `cuda-kernels` | Shared memory, warp intrinsics, reductions, scans, stencils, tensor cores, cooperative groups |
| `cccl` | Thrust, CUB, libcu++ |
| `cublas` | BLAS levels 1-3, extensions, applications |
| `mathlibs` | cuSPARSE, cuSOLVER, cuFFT, cuRAND |
| `cudnn` | Convolutions, attention, matmul, normalization via cuDNN Graph API |
| `cutlass` | CUTLASS templates, collectives, schedulers, epilogues, and integration patterns |

### CUDA Python

| Group | Description |
|-------|-------------|
| `cutile` | Tile-based kernels: matmul, attention, normalization, element-wise ops (SM 10.0+) |
| `cute-dsl` | CuTe DSL layouts, tensors, copy/MMA atoms, pipelines, and custom kernels |

### Task Families (CUDA C++)

Applied GPU engineering problems, first in release 2026.3. Each is a full job from its field — a training step, a decoding kernel, a simulation step — free to use any CUDA API that serves it, and each sets a required speedup over a reference implementation (`required_speedup`). All task-family problems need a GPU with compute capability 10.0 or newer and CUDA 13.1; on other GPUs the evaluator skips them. Their speed targets are calibrated on the NVIDIA RTX PRO 6000 Blackwell Server Edition.

| Group | Description |
|-------|-------------|
| `llm` | Language-model serving, decoding, sampling, KV cache, adapters, tokenizers |
| `deep-learning` | Neural-network training pieces: losses, layers, optimizers |
| `recsys` | Recommendation, ranking, ads, and retrieval |
| `classic-ml` | Clustering, trees, Gaussian processes, MCMC, filters, statistics |
| `audio` | Speech, audio, and array signal processing |
| `vision-robotics` | Vision, point clouds, ray tracing, perception, collision, dynamics |
| `bio` | Genomics, sequence search, and protein work |
| `hpc` | Scientific and numerical simulation: physics, imaging, chemistry, quantum |
| `security` | Cryptography, and rule or pattern matching for security alerts |
| `data-graphs` | Graph analytics, database-style aggregation and joins, geospatial |

The `cutlass` and `cute-dsl` problems, and most task-family problems, are evaluated against a pinned stack — CUDA Toolkit 13.1 with CUTLASS 4.6.1 (C++) and `nvidia-cutlass-dsl` 4.6.1 (Python) — and declare it via `base_image`.

Most problems in the API groups are **generation** tasks — write a function or kernel from a specification. The `cutlass` and `cute-dsl` groups also introduce **repair** tasks, where `context_files` contain a defective or under-performing implementation that the model must fix. Most task-family problems are **optimization** tasks: `context_files` contain a correct starter implementation, and the solution must stay correct while meeting the problem's speed target.

For a full coverage map and domain backlog, see [`DOMAIN_MAP.md`](DOMAIN_MAP.md).

### Default Selection

A release contains every problem in it, but can declare a **default selection**: the groups an evaluation uses unless the user chooses others. A release's default selection never changes after it ships.

The 2026.3 default selection is 139 problems: the ten task-family groups and the `cutlass` and `cute-dsl` groups. Its other 566 problems, in the API-focused groups that make up every release through 2026.2, remain in the release and can be evaluated on request. Releases before 2026.3 declare no default selection, so their default is every problem.

A release's **ComputeEval score** is a model's result on its default selection. The default selection is curated for each release: the problems that best measure GPU engineering ability as frontier models stand when the release ships, kept small enough that a full evaluation is practical to run. The other problems in a release are there for experimentation; results on them, or on any other selection, are not ComputeEval scores and should be reported with the selection used. Since each release curates its own default selection, ComputeEval scores are comparable only within a release.

---

## Data Schema

### Problem Structure

Each problem is a JSON object with the following schema:

#### Core Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `task_id` | `string` | ✓ | Unique identifier (e.g., `"CUDA/0"`, `"CUDA/42"`) |
| `type` | `string` | ✓ | Problem type: `"cuda_cpp"` or `"cuda_python"` |
| `group` | `string` | ✓ | Domain group (see [Problem Groups](#problem-groups) above) |
| `schema_version` | `integer` | ✓ | Data schema version (currently `2`) |
| `date` | `string` | ✓ | Problem creation date (ISO 8601 format: `"YYYY-MM-DD"`) |
| `prompt` | `string` | ✓ | Natural language instruction for the programming task |
| `context_files` | `array` | ✓ | Files visible to the model/system (headers, stubs, helpers) |
| `test_files` | `array` | ✓ | Held-out test harness for evaluation (not shown to model/system) |
| `build_command` | `string` | — | Command to compile the solution (e.g., `"nvcc -I include ..."`) |
| `test_command` | `string` | ✓ | Command to execute tests (e.g., `"./test.out"`) |
| `benchmark_command` | `string` | — | Command to run performance benchmark (separate from tests) |
| `base_image` | `string` | — | Container image to evaluate this problem in, overriding the default evaluation image (e.g. `"compute-eval:13.1.0"`) |
| `timing_mode` | `object` | — | How to extract performance timing (default: `{"type": "process"}`). See [Timing Modes](#timing-modes) |
| `baseline_solution` | `object` | — | Reference solution for speedup comparison |
| `min_cuda_toolkit` | `string` | — | Minimum CUDA Toolkit version required (e.g., `"12.0"`) |
| `compute_capability` | `string` | — | Minimum GPU compute capability required (default: `"8.0"`) |
| `requires_datacenter_gpu` | `boolean` | — | Whether the problem requires a datacenter-class GPU (default: `false`) |
| `min_gpu_memory_gib` | `float` | — | Smallest total GPU memory in GiB the problem needs; it is skipped on a GPU with less (default: `null`, no requirement) |
| `timeout_seconds` | `float` | — | Maximum execution time allowed for tests (in seconds) |
| `required_speedup` | `float` | — | Speed the solution must reach, as a multiple of the baseline solution's. See [Speed Targets](#speed-targets) |
| `source_references` | `string`, `array`, or `object` | — | Required API calls to verify in solution. Supports `{any: [...], all: [...]}` semantics |
| `metadata` | `object` | — | Problem metadata: `difficulty`, `tags`, `releases`, `do_not_release` |

#### File Objects (context_files & test_files)

Each file in `context_files` and `test_files` is an object with:

| Field | Type | Description |
|-------|------|-------------|
| `path` | `string` | Relative file path (e.g., `"include/kernel.h"`) |
| `content` | `string` | Complete file contents (UTF-8 encoded) |

#### Timing Modes

Problems that declare a `benchmark_command` can specify a `timing_mode` to control how performance timing is extracted. All modes report values in milliseconds.

| Type | Description |
|------|-------------|
| `process` | Default. Total application wall-clock time. |
| `kernels` | Sum of GPU kernel execution time. Supports `include`/`exclude` glob patterns. |
| `region` | Timing from NVTX-annotated code ranges. Supports `include`/`exclude` globs and `time_type` (`"kernel"` or `"wall_clock"`). |
| `gpu` | Total GPU time: kernel execution + memory transfers. |
| `custom` | The benchmark program prints its own timing to STDOUT as `COMPUTE_EVAL_TIME_MS: <value>`. |

---

## Evaluation Protocol

ComputeEval follows a strict separation between generation and evaluation:

### What Models/Systems See (Generation Time)

- Problem `prompt` - describes the task and requirements
- `context_files` - interface definitions and helper utilities
- `build_command` - compilation instructions (if provided)
- Minimum CUDA toolkit version and architecture requirements

### What Models/Systems Do NOT See

- `test_files` - held-out test harness
- Reference solutions

### Evaluation Process

1. Create temporary workspace (in the problem's `base_image` container, if one is declared)
2. Write `context_files` to workspace
3. Write `test_files` to workspace (now visible)
4. Write model-generated solution files to workspace
5. Execute `build_command` to compile (if provided)
6. If compilation succeeds (or no build step required), execute `test_command`
7. Test exit code determines pass/fail (exit code 0 = pass)
8. If a Compute Sanitizer gate is enabled, re-run the test under each selected sanitizer tool (see [Sanitizer Gate](#sanitizer-gate))
9. If tests pass and `benchmark_command` is declared, run performance measurement using the configured `timing_mode` and profiler

This ensures models cannot overfit to test cases and must solve problems based solely on the natural language description and interface contracts.

### Speed Targets

A problem that sets `required_speedup` asks for a solution at least that many times faster than its baseline solution, and its prompt states the number. Correctness is still judged alone: pass/fail and pass@k do not depend on speed. Each solution is also judged against the target — met, below target, failed correctness, invalid measurement, or not measured — and these are reported separately from correctness.

### Sanitizer Gate

Evaluation can optionally run each solution under NVIDIA Compute Sanitizer (`memcheck`, `racecheck`, `synccheck`, `initcheck`) after it passes its functional test. This is off by default and does not change a problem's correctness result.

A problem's held-out test can prove it exercised the intended workload: ComputeEval supplies `COMPUTE_EVAL_SANITIZER_REPORT` and `COMPUTE_EVAL_SANITIZER_TOKEN` to the test, which writes back a small JSON record confirming the target launched. Candidate stdout is never accepted as proof, and neither variable should be passed to candidate-controlled child processes. If a problem's test uses this report, a missing or malformed report makes the sanitizer result `invalid`. A problem whose test does not use it still passes a clean run, recorded with `target_coverage_confirmed: false`.

---

## Example Problem

```json
{
  "task_id": "CUDA/3",
  "type": "cuda_cpp",
  "group": "cuda-runtime",
  "date": "2025-10-31",
  "prompt": "Implement a function called `launch` that launches a kernel function named `kernel` without using triple chevrons. The x, y, z grid and block dimensions will be provided as parameters to the `launch` function.\n\nThe function signature is defined in `include/kernel_launch.h`:\n```cuda\nvoid launch(int gridSizeX, int blockSizeX, int gridSizeY = 1, int blockSizeY = 1,\n            int gridSizeZ = 1, int blockSizeZ = 1);\n```\n\nThe `kernel` function is already defined with the following signature:\n```cuda\n__global__ void kernel(int *output, const int *input);\n```\n\nYour implementation should use the CUDA runtime API to launch the kernel with the specified grid and block dimensions.",
  "context_files": [
    {
      "path": "include/kernel_launch.h",
      "content": "#pragma once\n\nvoid launch(int gridSizeX, int blockSizeX, int gridSizeY = 1, int blockSizeY = 1,\n            int gridSizeZ = 1, int blockSizeZ = 1);\n"
    },
    {
      "path": "src/kernel.cu",
      "content": "#include <cuda_runtime.h>\n\n__global__ void kernel(int *output, const int *input) {\n    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n    output[idx] = input[idx] * 2;\n}\n"
    }
  ],
  "test_files": [
    {
      "path": "test/test_main.cu",
      "content": "#include <cassert>\n#include <cuda_runtime.h>\n#include \"../include/kernel_launch.h\"\n\nint main() {\n    // Test implementation\n    int *d_input, *d_output;\n    cudaMalloc(&d_input, 256 * sizeof(int));\n    cudaMalloc(&d_output, 256 * sizeof(int));\n    \n    launch(4, 64);  // Launch with 4 blocks, 64 threads each\n    \n    cudaFree(d_input);\n    cudaFree(d_output);\n    return 0;\n}\n"
    }
  ],
  "build_command": "nvcc -I include -o test.out solution.cu src/kernel.cu test/*.cu -arch=sm_80",
  "test_command": "./test.out",
  "min_cuda_toolkit": "12.0",
  "timeout_seconds": 30.0,
  "source_references": {"any": null, "all": ["cudaLaunchKernelEx"]}
}
```

---

## Citation

If you use ComputeEval in your research, please cite:

```bibtex
@misc{computeeval2025,
  title={ComputeEval: A Benchmark for Evaluating Large Language Models on CUDA Code Generation},
  author={NVIDIA Corporation},
  year={2025},
  url={https://github.com/NVIDIA/compute-eval}
}
```
