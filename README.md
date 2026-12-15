# ComputeEval

A benchmark for evaluating LLM-generated CUDA code on **correctness** and **performance**.

ComputeEval provides a growing set of handcrafted CUDA programming challenges — spanning kernels, runtime APIs, GPU libraries, template/DSL kernel authoring, and applied GPU engineering in fields such as LLM serving, scientific computing, and genomics — along with tooling to generate, compile, and evaluate solutions from any LLM. Each problem includes a held-out test harness for functional correctness and can optionally include a performance benchmark that measures GPU execution time against a baseline solution.

Each release adds problems and evaluation features; see the [changelog](CHANGELOG.md). For longer technical write-ups, see the [Engineering Diaries](docs/papers/README.md).

## Benchmark Structure and Evaluation

### Problem Organization

Each problem in ComputeEval is stored as a directory under `data`, containing:

```
CUDA-0/
├── problem-spec.yaml      # Problem metadata and configuration
├── context/               # Files visible to the tested model/system (headers, helpers)
│   ├── include/
│   │   └── kernel.h       # Interface contract to implement
│   └── helpers/
│       └── helpers.cu     # Optional helper utilities
├── solution/              # Reference implementation (not shown to tested model/system)
│   └── solution.cu
└── test/                  # Test harness (not shown to tested model/system)
    └── test/
        └── test_main.cu
```

### Problem Groups

Problems are organized into **groups**. Each problem belongs to exactly one group, and a problem never changes group once it has shipped in a release.

Most groups name the CUDA API or library a problem exercises:

| Group | Language | Description |
|-------|----------|-------------|
| `cuda-runtime` | C++ | Kernel launch, memory management, streams, events, CUDA Graphs, cluster launch, occupancy |
| `cuda-kernels` | C++ | Shared memory, warp intrinsics, reductions, scans, stencils, tensor cores, cooperative groups |
| `cccl` | C++ | Thrust, CUB, libcu++ |
| `cublas` | C++ | BLAS levels 1-3, extensions, applications |
| `mathlibs` | C++ | cuSPARSE, cuSOLVER, cuFFT, cuRAND |
| `cudnn` | C++ | Convolutions, attention, matmul, normalization via cuDNN Graph API |
| `cutlass` | C++ | CUTLASS templates, collectives, schedulers, epilogues, and integration patterns |
| `cutile` | Python | Tile-based kernels: matmul, attention, normalization, element-wise ops (SM 10.0+) |
| `cute-dsl` | Python | CuTe DSL layouts, tensors, copy/MMA atoms, pipelines, and custom kernels |

From release 2026.3, **task-family groups** hold applied GPU engineering problems: full jobs from a field, such as a training step, a decoding kernel, or a simulation step, which are free to use any CUDA API that serves them. Most are optimization problems — make a correct starter implementation faster — and each sets a required speedup over a reference implementation (see [Performance Measurement](#performance-measurement)). All task-family problems need a GPU with compute capability 10.0 or newer and CUDA 13.1; on other GPUs the evaluator skips them. Their speed targets are calibrated on the NVIDIA RTX PRO 6000 Blackwell Server Edition.

| Group | Language | Description |
|-------|----------|-------------|
| `llm` | C++ | Language-model serving, decoding, sampling, KV cache, adapters, tokenizers |
| `deep-learning` | C++ | Neural-network training pieces: losses, layers, optimizers |
| `recsys` | C++ | Recommendation, ranking, ads, and retrieval |
| `classic-ml` | C++ | Clustering, trees, Gaussian processes, MCMC, filters, statistics |
| `audio` | C++ | Speech, audio, and array signal processing |
| `vision-robotics` | C++ | Vision, point clouds, ray tracing, perception, collision, dynamics |
| `bio` | C++ | Genomics, sequence search, and protein work |
| `hpc` | C++ | Scientific and numerical simulation: physics, imaging, chemistry, quantum |
| `security` | C++ | Cryptography, and rule or pattern matching for security alerts |
| `data-graphs` | C++ | Graph analytics, database-style aggregation and joins, geospatial |

The `cutlass` and `cute-dsl` problems, and most task-family problems, declare
`base_image: compute-eval:13.1.0`: they are evaluated against a pinned stack of CUDA Toolkit 13.1,
CUTLASS 4.6.1 and `nvidia-cutlass-dsl` 4.6.1. See [Evaluation Container Image](#evaluation-container-image).

For problem counts per group and the domain backlog, see [`DOMAIN_MAP.md`](DOMAIN_MAP.md).

### Default Selection

A release contains every problem in it, but it can declare a **default selection**: the groups a run uses when you name none. The default selection is part of the dataset — each release's `metadata.json` on HuggingFace names it — so it can change from one release to the next without a harness update, and it never changes for a release once that release ships.

Release 2026.3 contains 705 problems. Its default selection is 139 of them: the 114 problems in the ten task-family groups, plus the `cutlass` and `cute-dsl` groups. The other 566 problems — the API-focused groups that make up most of every release through 2026.2, which frontier models now largely saturate — are still part of 2026.3 and run with one flag. Releases before 2026.3 declare no default selection, so they run every problem, as they always have.

**The ComputeEval score** of a release is a model's result on that release's default selection, and it is the score we report. Each release's default selection is curated: the problems we judge best measure GPU engineering ability as frontier models stand when the release ships, kept small enough that a full evaluation stays practical to run. The rest of the release remains available for anyone who wants to experiment with it, but a result on any other selection is not a ComputeEval score; report it together with the selection it used. Because every release curates its own default selection, compare ComputeEval scores only within a release (2026.3 with 2026.3, not with 2026.2). For releases before 2026.3, whose default is every problem, the ComputeEval score is the result on the whole release.

| To run | `compute_eval_generate`, `compute_eval_harness generate_samples` | `compute_eval_harness harbor`, `compute_eval_harbor_export` |
|--------|------------------------------------------------------------------|-------------------------------------------------------------|
| The release's default selection | *(no flag)* | *(no flag)* |
| Every problem in the release | `--all_groups` | `--all-groups` |
| Only some groups | `--include '["cuda-kernels", "cccl"]'` | `--include cuda-kernels --include cccl` |
| The default selection minus some groups | `--exclude '["llm"]'` | `--exclude llm` |

With `--all_groups` (`--all-groups`), `--exclude` removes groups from every problem instead. `compute_eval evaluate_functional_correctness` takes no group flags: it evaluates exactly the groups the solutions were generated for.

Runs that use anything but the default selection add a marker to their output names — `-all`, or `-groups-<hash>` for chosen groups (for example `2026-3-all-gpt-5-0shot-solutions.tar.gz`) — so they never overwrite or resume a default run. The solutions file and the evaluation output record how the problems were chosen.

If a future release declares its default selection in a form your version of the harness cannot read, `generate_samples` runs every problem and warns that the result is not a ComputeEval score, while `harbor` and `compute_eval_harbor_export` stop before doing any work and ask you to upgrade or to choose groups yourself.

#### Problem Specification Format

The `problem-spec.yaml` file defines each problem's metadata and configuration:

```yaml
task_id: "CUDA/0"                     # Unique identifier (generally matches directory name)
date: "2024-12-19"                    # Problem creation date
problem_type: cuda_cpp                # Type: cuda_cpp or cuda_python
group: cuda-kernels                   # Domain group (see Problem Groups above)
prompt: "Implement a CUDA kernel..."  # Problem description shown to model

# Build and test configuration
build_command: "nvcc -I include -o test.out solution.cu test/*.cu"
test_command: "./test.out"
timeout_seconds: 30.0

# Optional: override the container image used by the Podman evaluator.
# Defaults to null (use localhost/compute-eval:<CTK_VERSION>).
# Ignored by the local evaluator.
base_image: null

# Requirements
min_cuda_toolkit: "13.1"             # Minimum CUDA version required

# Optional metadata
metadata:
  difficulty: medium                 # Problem difficulty level
  tags: [kernels, memory]            # Classification tags
  releases: [2025-1, 2025-2]         # Which releases include this problem
  do_not_release: false              # Default false; true keeps it out of every public release

source_references: null              # Optional: required API calls/symbols to verify
                                     #  - string: single item must be present
                                     #  - list of strings: all must be present
                                     #  - {any: [...]} at least one must be present
                                     #  - {all: [...]} all must be present
                                     #  - {all: [...], any: [...]} combines both
```

Example with source references requiring specific CUDA APIs:

```yaml
source_references:
  all: [cudaMalloc, cudaFree]        # Must use both malloc and free
  any: [cudaMemcpy, cudaMemcpyAsync] # Must use at least one copy method
```

### Evaluation Rules of Engagement

ComputeEval follows a strict separation between what systems/models see during generation versus what is used during evaluation:

**What the system/model sees (generation time):**
- Problem `prompt` - describes the task and requirements
- `context_files` - headers defining interfaces, optional helper utilities
- `build_command` - compilation instructions and flags
- Minimum CUDA toolkit version and architecture requirements

**What the system/model does NOT see:**
- `test_files` - held-out test harness that validates correctness
- `solution` - reference implementation directory

**During evaluation:**
1. A temporary workspace is created
2. `context_files` are written to the workspace
3. `test_files` are written to the workspace (now visible)
4. The model-generated solution files are written to the workspace
5. The `build_command` is executed to compile the unified workspace
6. If compilation succeeds, the `test_command` is executed
7. Test exit code determines pass/fail

Every problem ships a reference solution, and CI checks that each one builds and passes its tests.

### Performance Measurement

Problems can opt into performance measurement by declaring a `benchmark_command` in their `problem-spec.yaml`. This enables comparison of LLM-generated solutions against a known baseline on real GPU workloads.

For a required speedup, keep the number in `required_speedup` and use
`{{REQUIRED_SPEEDUP}}` in the prompt:

```yaml
required_speedup: 2.0
prompt: |-
  Optimize this operator. Correct output and at least {{REQUIRED_SPEEDUP}} times
  the starter's speed are required.
```

Only the prompt is a template: context files such as READMEs should refer to the task statement
instead of repeating the number. Published problems contain the rendered prompt.

A speed target does not change correctness: `passed` and `pass@k` still measure correctness
alone. Each graded solution for a problem with a target also reports `performance_status`
(`target_met`, `below_target`, `correctness_failed`, `invalid`, or `not_measured`) and
`performance_passed`, and the evaluation output counts them under `performance_outcomes`. These
are reported even without `--profile_mode`, so a missing measurement is never mistaken for a pass.


#### Opting In

Add `benchmark_command` and optionally `timing_mode` to your problem spec:

```yaml
# Functional correctness (required)
test_command: "./test.out"

# Performance measurement (optional)
benchmark_command: "./benchmark.out"
timing_mode:
  type: region
  include: ["matmul*"]
```

The `benchmark_command` is fundamentally different from `test_command`:

- **`test_command`** validates correctness — it tests edge cases, boundary conditions, and error handling
- **`benchmark_command`** exercises a typical workload — it simulates realistic GPU work that can be profiled and compared against a baseline solution

The benchmark command runs only after the solution passes all functional tests. If a `baseline_solution` is provided for the problem, the framework computes speedup as `baseline_time / solution_time`.

#### Timing Modes

The `timing_mode` field controls how performance timing is extracted. All modes report values in **milliseconds**.

| Mode | Type | Description |
|------|------|-------------|
| `process` | Default | Total application wall-clock time (`application_duration_ms` from profiler summary) |
| `kernels` | Profiler | Sum of GPU kernel execution time. Supports `include`/`exclude` glob patterns to filter by kernel name |
| `region` | Profiler | Timing from NVTX-annotated code ranges. Supports `include`/`exclude` globs and `time_type` (`"kernel"` or `"wall_clock"`) |
| `gpu` | Profiler | Total GPU time: kernel execution + memory transfers |
| `custom` | Self-reported | The benchmark program prints its own timing to STDOUT (see below) |

The profiler-based modes (`process`, `kernels`, `region`, `gpu`) require a `--profile_mode` to be specified at evaluation time (see [Profiling Modes](#profiling-modes)). The `custom` mode does not require a profiler.

**Timing mode examples in `problem-spec.yaml`:**

```yaml
# Default: total application wall-clock time
# (timing_mode defaults to "process" if omitted)
timing_mode:
  type: process

# Only count specific kernels
timing_mode:
  type: kernels
  include: ["matmul_*", "*_optimized"]
  exclude: ["debug_*"]

# NVTX region kernel time (time_type defaults to "kernel")
timing_mode:
  type: region
  include: ["PerfTest*"]

# NVTX region wall-clock time (overrides the default time_type)
timing_mode:
  type: region
  include: ["PerfTest*"]
  time_type: wall_clock

# Total GPU time (kernels + memory transfers)
timing_mode:
  type: gpu

# Self-reported timing from STDOUT
timing_mode:
  type: custom
```

#### Region Timing with NVTX

The `region` timing mode uses [NVTX](https://nvidia.github.io/NVTX/) (NVIDIA Tools Extension) to measure annotated code ranges. Problem authors wrap the performance-critical section of their benchmark with NVTX push/pop calls, and the profiler attributes kernel execution and wall-clock time to those ranges.

**C++ (NVTX is included in the CUDA Toolkit):**

```cpp
#include <nvToolsExt.h>

// In your benchmark harness:
nvtxRangePushA("matmul_benchmark");
matmul_kernel<<<grid, block>>>(A, B, C, N);
cudaDeviceSynchronize();
nvtxRangePop();
```

**Python (the `nvtx` package is pre-installed in evaluation containers):**

```python
import nvtx

# As a context manager:
with nvtx.annotate("matmul_benchmark"):
    result = my_matmul(A, B)
    torch.cuda.synchronize()

# Or as a decorator:
@nvtx.annotate("matmul_benchmark")
def run_benchmark():
    return my_matmul(A, B)
```

#### Custom Timing

The `custom` timing mode lets the benchmark program report its own wall-clock time. This is useful when you need full control over timing (e.g., using CUDA events, excluding warmup iterations, or timing host-side logic).

The benchmark program must print a line to STDOUT matching this format:

```
COMPUTE_EVAL_TIME_MS: <value>
```

The value must be in **milliseconds**. If multiple matching lines are printed (e.g., warmup iterations), the last one is used.

**C++:**

```cpp
cudaEvent_t start, stop;
cudaEventCreate(&start);
cudaEventCreate(&stop);

cudaEventRecord(start);
my_kernel<<<grid, block>>>(args);
cudaEventRecord(stop);
cudaEventSynchronize(stop);

float ms = 0;
cudaEventElapsedTime(&ms, start, stop);
printf("COMPUTE_EVAL_TIME_MS: %f\n", ms);
```

**Python:**

```python
import torch

start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()
result = my_function(A, B)
end.record()
torch.cuda.synchronize()

elapsed_ms = start.elapsed_time(end)
print(f"COMPUTE_EVAL_TIME_MS: {elapsed_ms}")
```

#### Profiling Modes

When evaluating solutions, the `--profile_mode` flag controls which profiler is used to collect GPU metrics. This applies to all timing modes except `custom`.

| Mode | Description |
|------|-------------|
| *(not set)* | No performance profiling. Functional correctness only. |
| `cupti` | Lightweight profiler using CUPTI via `LD_PRELOAD`. Collects kernel timing, memory transfers, and NVTX ranges. Lower overhead, suitable for most workloads. |
| `ncu` | NVIDIA Nsight Compute profiler. Collects detailed metrics including SM throughput and DRAM throughput percentages. Requires GPU profiling permissions. Higher overhead — reduce `n_workers` to avoid contention. |

### Problem Distribution

Released problems are published on the [nvidia/compute-eval](https://huggingface.co/datasets/nvidia/compute-eval) HuggingFace dataset, the source of truth for every release. The evaluation harness downloads and caches them automatically; no manual download is required.

Each release is published as a directory holding:
- **`metadata.json`** — Release version, creation timestamp, problem count, per-problem integrity hashes, and, from 2026.3, the release's [default selection](#default-selection)
- **`problems.jsonl`** — Every problem in the release, one JSON object per line, with all fields from `problem-spec.yaml` plus embedded `context_files` and `test_files`

The current release is at `data/`, and every release, the current one included, is also at `data/archive/<release>/`. See the [dataset card](DATASET_CARD.md) for the full layout. `metadata.json` records an MD5 per problem, so you can tell exactly which problems changed between two releases.

#### Release Support

ComputeEval follows a continuous delivery model. We are committed to **permanently supporting all previous releases** so model developers can:
- Track progress over time against a fixed baseline
- Compare results with published benchmarks
- Ensure reproducibility of evaluation results

What supporting a release means in practice:

- **The problem set is fixed.** A shipped release never gains or loses problems. New problems land in the next release. A problem that becomes obsolete is left out of new releases, but stays in every release that already contains it.
- **Groups and default selections are fixed.** A problem never changes group, and a release's default selection never changes after it ships, so per-group results and ComputeEval scores stay comparable.
- **Each problem's intent is fixed.** If a problem should become harder or ask something different, it ships as a *new* problem; the original is left alone.
- **Defects still get fixed.** Ambiguous prompts, buggy headers, and flawed tests are corrected in place and flow into republished archives, so a release measures its stated intent more accurately over time. See [Versioning](DATASET_CARD.md#versioning).

#### Choosing a Release

Every command that loads problems takes a `release` and an `hf_revision` option:

- **No release** — the current release. When a new release ships, you get it automatically.
- **`release`** (for example `2026-2`) — that release, permanently. It keeps the same problem set after newer releases ship, and picks up defect fixes as they are published. Pin a release when you need results that stay comparable over time.
- **`hf_revision`** (power users) — pins the HuggingFace dataset to an exact commit hash, branch, or tag, for bit-exact reproducibility. It opts out of defect fixes, so prefer `release` unless you need identical bytes. With no `release`, you get whatever release was current at that revision; with a `release`, that release must exist at that revision. Dataset releases from 2026.3 onward are tagged with their version (for example `2026.3`); for earlier ones, use a commit hash from the dataset's history.

The option is `--release` and `--hf_revision` for `compute_eval` and `compute_eval_generate`, and `--release` and `--hf-revision` for `compute_eval_harness harbor` and `compute_eval_harbor_export`. Output files are always named after the release that was actually loaded.


## Setup

### Prerequisites

- Python 3.12+
- NVIDIA GPU
- [Podman](https://podman.io/) — required for `--mode=podman`, the recommended evaluation mode
- CUDA Toolkit 13.1 or greater — required only for `--mode=local`; Podman mode provides the toolkit inside the container image

### Installation

```bash
# Evaluation harness (CLI + evaluation framework)
pip install nvidia-compute-eval[eval]

# Solution generator (CLI + generation framework)
pip install nvidia-compute-eval[gen]

# Both
pip install nvidia-compute-eval[all]

# Core data models and dataset loading API only
pip install nvidia-compute-eval
```

For development from source:

```bash
uv sync --extra eval
uv sync --extra gen
# or both:
uv sync --all-extras
```

### Evaluation Modes

The harness runs generated code in one of two modes, selected with the `--mode` flag:

- **`podman` (recommended)** — Executes each solution inside an isolated container built from `docker/Dockerfile.eval`. The image ships the CUDA Toolkit and a prebuilt CUPTI profiler, so functional correctness and CUPTI profiling work with no additional setup. This mode also provides the strongest isolation for untrusted model-generated code.
- **`local`** — Executes solutions directly on the host. Requires a local CUDA Toolkit installation and, for CUPTI profiling, a compiled profiler library (see [Local CUPTI Profiling](#local-cupti-profiling)).

### Local CUPTI Profiling

CUPTI profiling in `--mode=local` requires the `libcuda_profile.so` shared library. Podman mode builds this automatically inside the container image; for local mode, build it once after installation.

If ComputeEval is installed as a package, build the library in place with the bundled CLI:

```bash
compute_eval_build_profiler
```

This compiles `libcuda_profile.so` next to the packaged profiler sources, where the harness locates it automatically. A C++ compiler and the CUDA Toolkit (including the CUPTI headers and libraries) must be available. Set `CUDA_HOME` if the toolkit is not at `/usr/local/cuda`.

When working from a source checkout, build directly with the provided `Makefile`:

```bash
cd compute_eval/cuda_tools && make
```

To use a profiler library built elsewhere, point the harness at it explicitly:

```bash
export CUPTI_PROFILER_LIB=/path/to/libcuda_profile.so
```

### Evaluation Container Image

Podman mode executes solutions inside an isolated container built from
`docker/Dockerfile.eval`. Build it locally from the repo root:

```bash
podman build -f docker/Dockerfile.eval -t compute-eval:13.1.0 .
```

The harness defaults to `localhost/compute-eval:<CTK_VERSION>`, which
resolves to the image you just built in Podman's local store — no registry
login required.

If you prefer to build with Docker, transfer the image to Podman afterwards:

```bash
docker build -f docker/Dockerfile.eval -t compute-eval:13.1.0 .
docker save compute-eval:13.1.0 | podman load
```

To use a different toolkit version or pull from a remote registry, set the
environment variables before running the harness:

```bash
# Use a different CUDA toolkit version
export CTK_VERSION="13.2.0"

# Pull from a remote registry instead of building locally
export IMAGE_REGISTRY="registry.example.com/my-org"
```

The full image reference used is `<IMAGE_REGISTRY>/compute-eval:<CTK_VERSION>`.

The image also pins CUTLASS: the C++ headers at `/opt/cutlass` (exposed as `CUTLASS_PATH`) and the
`nvidia-cutlass-dsl` wheel, both at 4.6.1. Problems that set `base_image` are evaluated in that image by
the Podman evaluator. The local evaluator ignores `base_image`, so under `--mode=local` they build only if
you reproduce that stack yourself.

### Pre-commit Hooks

Set up pre-commit hooks for code quality:

```bash
uv sync --group dev
uv run pre-commit install
```

### API Keys

Generation talks to any OpenAI-compatible endpoint. Export one API key, and pass the provider's endpoint with
`--base_url` unless it is OpenAI:

| Provider | Key | `--base_url` |
|----------|-----|--------------|
| OpenAI | `OPENAI_API_KEY` | *(default)* |
| Anthropic | `ANTHROPIC_API_KEY` | `https://api.anthropic.com/v1/` |
| NVIDIA NIM ([build.nvidia.com](https://build.nvidia.com)) | `NEMO_API_KEY` | `https://integrate.api.nvidia.com/v1` |

If more than one is set, the first in the order `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `NEMO_API_KEY` is used,
whatever the endpoint, so set only the one you need.

## Usage

**Note:** This repository executes machine-generated CUDA code.
While it's unlikely that the code is malicious, it could still pose potential risks.
Therefore, all code execution requires the `--mode` flag to be set explicitly to `podman` or `local`.
We strongly recommend using Podman mode or a sandbox environment (e.g., a virtual machine) when running generated code to minimize security risks.

### Generating Solutions

Generate solutions for a release's problems — its [default selection](#default-selection) unless you choose groups — and write a solutions datapack ready for evaluation.

```bash
# Set your API key (OpenAI, Anthropic, or NVIDIA NIM)
export OPENAI_API_KEY="<your-key>"

compute_eval_generate generate_samples \
  --model gpt-5 \
  --solutions_per_problem 5 \
  --n_workers 8
```

For NVIDIA NIM or any other OpenAI-compatible endpoint, pass `--base_url`:

```bash
export NEMO_API_KEY="<your-nvidia-key>"

compute_eval_generate generate_samples \
  --model nvidia/nemotron-3-super-120b-a12b \
  --base_url https://integrate.api.nvidia.com/v1 \
  --solutions_per_problem 5 \
  --n_workers 8
```

This will:
- Load the release's default selection from the HuggingFace dataset (cached locally after first download)
- Generate `solutions_per_problem` completions per problem using the specified model
- Write a solutions datapack (e.g., `2026-3-gpt-5-0shot-solutions.tar.gz`) ready for evaluation

Generation is resumable — if you interrupt it, re-running with the same arguments picks up where it left off using intermediate files in `--temp_dir`.

Use `--include`, `--exclude`, or `--all_groups` to choose other problems (see [Default Selection](#default-selection)):

```bash
compute_eval_generate generate_samples \
  --model gpt-5 \
  --include '["cccl", "cublas"]'
```

Parameters can also be supplied via a YAML config file (CLI arguments take precedence):

```yaml
# gen-config.yaml
release: "2026-3"
model: gpt-5
solutions_per_problem: 5
n_workers: 8
```

```bash
compute_eval_generate generate_samples --config_file=gen-config.yaml
```

#### Few-shot generation

`compute_eval_generate` is a zero-shot alias over the unified generator. For
few-shot prompting — where the model is shown completed example problems before
the target — use the `compute_eval_harness` CLI, which exposes the same
arguments plus `--num_shots` and `--demonstrations_dir`:

```bash
compute_eval_harness generate_samples \
  --model gpt-5 \
  --num_shots 3 \
  --demonstrations_dir path/to/demonstrations \
  --solutions_per_problem 5
```

`--demonstrations_dir` is required whenever `--num_shots` is above 0. The package
ships three reviewed demonstrations; print their directory with
`python -c "from compute_eval.generation.prompting import packaged_demonstrations_dir as d; print(d())"`.
The unified CLI also supports raw text-completion endpoints (`--api_mode completion`),
custom stop sequences (`--stop`), and `--limit` to generate for only the first N
problems in a shuffled order fixed by `--seed` (default `0`). Besides the solutions
datapack, it writes the problems it generated for as
`<release>-seed<seed>-n<count>-problems.tar.gz`.

#### Answer format and long prompts

Every problem gets the same prompt (`prompt_format_version` `compute-eval-full-file-v2`). Its target files are the
paths in the problem's `solution/`: one for most problems, several for many task-family problems. Their content is
never shown. The prompt shows each target as a scaffold and asks for one fenced code block per file, with the path on
the block's first line: `// file: src/kernel.cu` or `# file: pkg/mod.py`.

- A target the answer leaves out keeps its version from the context files (a task-family problem's starter, for
  example), or is absent if the context has none.
- The answer may add source and header files under a top-level directory that already holds a target. It may not
  replace any other context file or touch the hidden tests.
- An answer with no usable block is an empty solution, which fails. With `--debug`, each solution's `parse_info` lists
  missing targets, new files and ignored blocks.
- The label styles that single-file answers used before 2026.3 still parse.

Context data files over 20,000 characters (base64 audio, token-ID lists; never source, headers, build files or
documentation) are replaced in the prompt by a one-line note giving their name and size. They are still there when the
solution is built and graded. This affects four 2026.3 problems.

These samples count as failures, are never dropped from pass@k, and are counted by reason at the end of the run:

- `prompt_too_large`: the prompt is longer than `--max_prompt_chars` (default `400000` characters, about 100K tokens;
  `0` turns the check off) and is not sent.
- `context_length_exceeded`: the provider rejected the prompt as longer than the model's context window.
- `output_token_limit`: the answer reached `--max_tokens` before any usable code. Raise `--max_tokens`, or lower
  `--reasoning` for a reasoning model. Every answer that reached the limit records `output_token_limit: true`.
- `provider_error`: only with `on_provider_error: record` (below).

If the prompt fits but prompt plus `--max_tokens` does not, the run stops and asks you to lower `--max_tokens`. An
answer cut off inside a block although the provider did not report the output limit records
`truncated_without_length_signal: true` and is graded as written.

#### Request settings, provider errors and resume

| Setting | Default | What it does |
| --- | --- | --- |
| `request_timeout` | `900` | Seconds to wait for a response (with `stream`, for each chunk). |
| `stream` | `false` | Stream the answer, so that a long answer does not meet a gateway's idle timeout. |
| `max_retries` | `10` | Backoff retries for HTTP 429, 500, 502, 503 and 504. |
| `client_max_retries` | library default (2) | Retries inside the OpenAI client library, before `max_retries` counts a failure. Set it to `0` with a long `request_timeout`, or a stalled request waits out several timeouts. |
| `stop` | built-in | Stop strings. `[]` sends none, for providers that reject the field; the answer is then cut at the built-in strings before it is parsed. |
| `record_metadata` | `false` | Store `generation_info` with each answer: model, endpoint host, request settings, finish reason, token usage, retries and timing. Evaluation ignores it. |
| `on_provider_error` | `abort` | `abort` stops the run at the first request that fails for good; `record` goes on (below). |

These apply to raw completion mode (`--api_mode completion`) too. An example for a model that needs a large output
budget and a long timeout behind a gateway:

```yaml
# long-answers.yaml  (compute_eval_harness generate_samples --config_file long-answers.yaml)
model: my-model
base_url: https://inference.example.com/v1
max_tokens: 128000
stream: true
request_timeout: 3600
client_max_retries: 0
on_provider_error: record
```

**Provider errors.** A request fails for good on a timeout, a connection error, the last retry, an HTTP error other
than a context-window error, an unreadable response, or a broken stream. By default the run then stops. With
`on_provider_error: record`, which also turns on `record_metadata`, the sample becomes an empty solution with
`failure_reason: "provider_error: <label>: <message>"` and the run goes on. These samples grade as failures, so before
you report a score, run the same command again with the same `--temp_dir`: only the failed samples are requested.
Record mode still stops the run on bad credentials (HTTP 401 or 403), when 5 requests fail before any gets a reply, and
on a `--max_tokens` too large for the context window. If a run in record mode ends with an error, do not grade the
datapack it wrote. Keys and bearer tokens in provider messages are replaced with `[redacted]`.

**Saving and resume.** Each answer is saved to `--temp_dir` as soon as it arrives, so a run that stops or is killed
keeps every answer it received. To resume, run the same command with the same `--temp_dir`: only missing and failed
samples are requested. Resume does not check that the model or settings match, so use a new `--temp_dir` when you
change them. If resume cannot read a saved answer back, it stops and names the file; resume with the same locale
settings (`LC_ALL`, `LANG`, `PYTHONUTF8`) as the run that wrote it.

#### Agent-based generation (`harbor`)

The generators above issue a single prompt per problem. To instead let a coding
agent work a problem inside a sandboxed container — reading files, compiling,
and iterating — use the `harbor` subcommand:

```bash
compute_eval_harness harbor generate \
  --agent claude-code \
  --model <model-id> \
  --docker-image compute-eval-harbor-agent:latest \
  --attempts 1 \
  --concurrency 4
```

`--docker-image` is required and is used verbatim, so the image must ship the
full solve toolchain (compilers, profilers, and the agent CLI). Build
`docker/harbor-agent/Dockerfile` for a working default. Supported agents are
`claude-code` (default), `opencode`, `codex`, `grok-build`, `cursor-cli` and
`pi` (see [Codex, Grok Build, Cursor and Pi](#codex-grok-build-cursor-and-pi));
OpenCode additionally accepts `--opencode-config` and requires a model.

Passing `--allow-host` puts the task on Harbor's allowlist network policy,
restricting agent egress to the hostnames, wildcards, IPs, or CIDRs you name
(repeatable). Without it no allowlist is applied, so the agent inherits the
container runtime's default network access. Use `--forward-env` to pass named
environment variables through to the agent — useful for credentials a mounted
`--skills-dir` needs.

Useful execution flags: `--attempts` (agent attempts per problem),
`--concurrency` (parallel trials), `--timeout` (seconds per agent, default
1800), `--gpus` (per task; `0` for CPU-only debugging), `--max-retries` with
`--retry-include`, `--limit`, and `--resume` to continue an interrupted run.
Problems are downloaded for the current release, or the one named by
`--release` (see [Choosing a Release](#choosing-a-release)), or come from
`--problems` to point at a local problems archive (`.tar.gz`) or YAML source
directory. A run covers the release's default selection unless you pass
`--include`, `--exclude`, or `--all-groups` (see [Default Selection](#default-selection));
`--limit` then samples from those problems, and `--resume` refuses to continue a
run that chose its problems differently.

The run writes `<release>-<model>-solutions.tar.gz` alongside per-run
`-harbor-usage.jsonl` and `-harbor-trajectories.tar.gz` artifacts, so token
usage and full agent transcripts are recoverable after the fact. The solutions
datapack is evaluated exactly like any other.

##### Codex, Grok Build, Cursor and Pi

These agents run a CLI pinned in the agent image. Build the agent's stage with
`docker/harbor-agent` as the build context:

```bash
docker build --target codex -t compute-eval-harbor-agent:codex docker/harbor-agent
```

The `grok-build` and `cursor-cli` stages check each download against a pinned
SHA-256. To build another version, also pass its `GROK_SHA256_X64`/`_ARM64` or
`CURSOR_SHA256_X64`/`_ARM64`, or an empty value to skip the check.

| `--agent` | CLI in the image | Key | `--model` |
|---|---|---|---|
| `codex` | Codex CLI 0.177.3 | `OPENAI_API_KEY` | required, `openai/<model>` |
| `grok-build` | Grok Build 1.0.106 | `XAI_API_KEY` | optional, `xai/<model>` |
| `cursor-cli` | Cursor CLI 2026.12.10-bbb5732 | `CURSOR_API_KEY` | required, `cursor/<model>` |
| `pi` | Pi 1.10.0 | the model provider's key, for example `ANTHROPIC_API_KEY` | required, `<provider>/<model>` |

Keys and endpoint variables (such as `OPENAI_BASE_URL`) come from the launch
environment. With a custom endpoint, Pi also needs `--api-style`, for example
`--api-style openai-responses`.

```bash
compute_eval_harness harbor generate \
  --agent codex \
  --model openai/<model-id> \
  --reasoning-effort high \
  --docker-image compute-eval-harbor-agent:codex
```

`--reasoning-effort` applies to `claude-code`, `codex`, `grok-build` and `pi`.
For `cursor-cli`, put the effort in the model id (`--model cursor/<model>-high`).
Usage rows record `agent_version`, `reasoning_effort` and `image`, and
`--resume` refuses a different `--reasoning-effort`. Behind a custom endpoint,
`grok-build` does not send the effort.

##### Optimize mode

`harbor optimize` targets performance rather than initial correctness. The agent
receives the full problem context, including test files, and starts from the
known-good baseline solution already placed in its workspace; its job is to make
it faster. Problems without a `benchmark_command` are skipped, since there is
nothing to measure a speedup against. Output is suffixed `-optimize-solutions.tar.gz`.

```bash
compute_eval_harness harbor optimize \
  --agent claude-code \
  --model <model-id> \
  --docker-image compute-eval-harbor-agent:latest
```

### Evaluating Solutions

```bash
compute_eval evaluate_functional_correctness \
  --release=2026-3 \
  --solutions_datapack=2026-3-gpt-5-0shot-solutions.tar.gz \
  --mode=podman \
  --k='(1, 3)' \
  --n_workers=4
```

This will:
- Load the problems the solutions were generated for, from the HuggingFace dataset (cached locally after first download)
- Build and execute each solution in an isolated workspace with the test harness
- Output structured JSON with `pass@k` metrics and problem count
- Write results to a graded solutions file (auto-named per datapack, e.g., `2026-3-gpt-5-0shot-graded-solutions.jsonl`)

**Note:** The `k` parameter can be a single integer (`--k=1`) or a tuple (`--k='(1, 3)'`). For accurate pass@k estimates, ensure `max(k) <= solutions_per_problem`.

### Batch Evaluation

Pass a directory instead of a single file to evaluate multiple solution datapacks at once:

```bash
compute_eval evaluate_functional_correctness \
  --release=2026-3 \
  --solutions_datapack=./solutions/ \
  --mode=podman \
  --k=1 \
  --n_workers=4
```

All `*-solutions.tar.gz` files in the directory will be evaluated and each produces a separate graded-solutions file.

### Using a Config File

Parameters can be provided via a YAML config file (CLI arguments take precedence):

```yaml
# eval-config.yaml
release: "2026-3"
mode: podman
k: 1
n_workers: 4
```

```bash
compute_eval evaluate_functional_correctness \
  --config_file=eval-config.yaml \
  --solutions_datapack=2026-3-gpt-5-0shot-solutions.tar.gz
```

## Command Reference

### `evaluate_functional_correctness`

Evaluates the functional correctness of generated solutions by compiling and executing them against held-out test suites. Outputs structured JSON with `pass@k` metrics.

#### Configuration Parameters

All parameters can be specified in a YAML config file or passed as CLI arguments (CLI arguments take precedence).

- `release` (str | None): Release to evaluate solutions for (e.g., `"2025-3"`). When not set, the current release; the solutions datapack must then have been generated for it. See [Choosing a Release](#choosing-a-release). Default: `None`
- `hf_revision` (str | None): Pin the HuggingFace dataset to a commit hash, branch, or tag. See [Choosing a Release](#choosing-a-release). Default: `None`
- `solutions_datapack` (str): Path to a solutions datapack file or a directory containing multiple `*-solutions.tar.gz` files for batch evaluation. **Required.**
- `problems_source` (str | None): Where to load problems from. When not set, problems are loaded from the [HuggingFace dataset](https://huggingface.co/datasets/nvidia/compute-eval) and cached locally. A `.tar.gz` path opens that problems archive directly. Any other path is treated as a directory of YAML problem specs. Default: `None`
- `mode` (str | None): Evaluation execution mode. Must be set to `"podman"` or `"local"` to allow execution. Default: `None`
- `k` (int | tuple[int, ...]): K value(s) for pass@k evaluation. Default: `1`
- `n_workers` (int): Number of worker threads. Default: `4`
- `profile_mode` (str | None): Profiling mode for performance analysis. `"cupti"` for lightweight CUPTI profiling, `"ncu"` for NVIDIA Nsight Compute, or `None` to disable profiling. Only affects problems that declare a `benchmark_command`. Default: `None`
- `sanitizer_mode` (str | list[str]): Optional Compute Sanitizer gate. Use `"none"` (default), `"all"`, one tool, or a comma-separated/list subset of `memcheck`, `racecheck`, `synccheck`, and `initcheck`.

#### Compute Sanitizer

Compute Sanitizer is disabled by default. Enable memcheck alone:

```bash
compute_eval evaluate_functional_correctness \
  --release=2026-1 \
  --solutions_datapack=2026-1-my-solutions.tar.gz \
  --mode=podman \
  --sanitizer_mode=memcheck
```

Run any subset with a comma-separated selector, or use `all` for all four tools:

```bash
--sanitizer_mode=memcheck,racecheck
--sanitizer_mode=all
```

A YAML config may use a list:

```yaml
sanitizer_mode:
  - memcheck
  - synccheck
```

Selected tools always run in the order `memcheck`, `racecheck`, `synccheck`, `initcheck`, regardless of input order. A solution must first pass its normal `test_command`, which then runs under every selected tool. Findings from any tool, including racecheck warnings, fail the sanitizer gate. All selected tools still run so the graded result contains a complete diagnostic record.

The sanitizer gate applies to submitted solutions only. Timing baselines still run their normal correctness and benchmark commands; gold/baseline sanitation belongs in corpus authoring and release validation rather than being repeated for every grading run.

A problem's hidden test can also report that it exercised the intended workload. During each sanitized run, ComputeEval provides `COMPUTE_EVAL_SANITIZER_REPORT` and `COMPUTE_EVAL_SANITIZER_TOKEN` to the hidden test. After confirming the target launches, the hidden test writes JSON to the report path:

```json
{"token": "<value from COMPUTE_EVAL_SANITIZER_TOKEN>", "target_launches": 1}
```

The hidden harness should not pass either variable to candidate-controlled child processes. Candidate stdout is never accepted as coverage proof. ComputeEval checks the problem's hidden test files for references to `COMPUTE_EVAL_SANITIZER_REPORT`. If any file references it, a missing or malformed report makes the run `invalid` and blocks benchmarking. Otherwise, a run with no sanitizer findings passes with `target_coverage_confirmed: false`, and benchmarking continues. In both cases, sanitizer findings fail the gate. Missing sanitizer summaries or logs, a non-zero sanitizer exit, and timeouts make the run `invalid`. After every tool passes, ComputeEval reruns the normal correctness test before benchmarking.

#### Performance Profiling

To enable performance profiling during evaluation, pass `--profile_mode`:

```bash
compute_eval evaluate_functional_correctness \
  --release=2026-3 \
  --solutions_datapack=2026-3-gpt-5-0shot-solutions.tar.gz \
  --mode=podman \
  --profile_mode=cupti \
  --n_workers=2
```

When profiling is enabled, problems with a `benchmark_command` will be profiled after passing functional tests. The results include timing, throughput, and optional speedup metrics against baseline solutions.

In `--mode=local`, `--profile_mode=cupti` additionally requires the profiler library to be built (see [Local CUPTI Profiling](#local-cupti-profiling)).

**Using Nsight Compute (`ncu`):**

The `ncu` profiler collects detailed per-kernel metrics (SM throughput, DRAM throughput) but requires GPU profiling permissions and has higher overhead. Reduce `n_workers` (e.g., to 2) to avoid GPU contention.

```bash
compute_eval evaluate_functional_correctness \
  --release=2026-3 \
  --solutions_datapack=2026-3-my-solutions.tar.gz \
  --mode=local \
  --profile_mode=ncu \
  --n_workers=2
```

**Example output** (abridged; the full output also lists the `groups`, the `selection` and per-group `metrics_by_group`):

```json
{
  "pass_at_k": {
    "skipped": 0.0,
    "pass@1": 0.8
  },
  "total_problem_count": 5,
  "evaluated_problem_count": 5,
  "performance_outcomes": {
    "sample_count": 5,
    "not_measured": 0,
    "invalid": 0,
    "correctness_failed": 1,
    "below_target": 2,
    "target_met": 2
  },
  "performance_analysis": {
    "invalid_skipped": 1,
    "avg_solution_time_ms": 0.065,
    "avg_sm_throughput_pct": 45.2,
    "avg_dram_throughput_pct": 23.8
  }
}
```

---

### `generate_samples`

Generates solutions for a release's problems — its [default selection](#default-selection) unless you choose groups — and writes a solutions datapack ready for evaluation with `compute_eval evaluate_functional_correctness`.

Requires `nvidia-compute-eval[gen]` to be installed.

#### Configuration Parameters

All parameters can be specified in a YAML config file or passed as CLI arguments (CLI arguments take precedence).

- `release` (str | None): Release to generate solutions for. When not set, the current release. See [Choosing a Release](#choosing-a-release). Default: `None`
- `hf_revision` (str | None): Pin the HuggingFace dataset to a commit hash, branch, or tag. See [Choosing a Release](#choosing-a-release). Default: `None`
- `model` (str): Model name. **Required.** Examples: `"gpt-5"`, `"nvidia/nemotron-3-super-120b-a12b"`
- `base_url` (str | None): Base URL for the model API. Defaults to the OpenAI API. Default: `None`
- `problems_source` (str | None): Where to load problems from. When not set, problems are loaded from the [HuggingFace dataset](https://huggingface.co/datasets/nvidia/compute-eval) and cached locally. A `.tar.gz` path opens that problems archive directly. Any other path is treated as a directory of YAML problem specs. Default: `None`
- `solutions_per_problem` (int): Number of solutions to generate per problem. Default: `1`
- `n_workers` (int): Number of parallel worker threads. Default: `4`
- `system_prompt` (str): System prompt for the model. Defaults to the built-in CUDA engineer prompt.
- `reasoning` (str | None): Reasoning effort level. One of `"low"`, `"medium"`, `"high"`. Mutually exclusive with `thinking`. Default: `None`
- `thinking` (bool | None): Enable extended thinking for models that support it. Mutually exclusive with `reasoning`. Default: `None`
- `temperature` (float | None): Sampling temperature. Default: `None`
- `top_p` (float | None): Nucleus sampling probability. Default: `None`
- `max_tokens` (int | None): Maximum tokens to generate. Default: `None`
- `request_timeout`, `stream`, `max_retries`, `client_max_retries`, `stop`, `record_metadata`, `on_provider_error`: request settings and what to do when a request fails. See [Request settings, provider errors and resume](#request-settings-provider-errors-and-resume). Defaults: `900`, `false`, `10`, the client library's default, the built-in stop strings, `false`, `abort`
- `temp_dir` (str | None): Directory for intermediate per-problem result files (enables resume). Defaults to the model name. Default: `None`
- `output_dir` (str | None): Directory for the final solutions datapack. Defaults to the current directory. Default: `None`
- `debug` (bool): Include raw prompts and completions in the output for debugging. Default: `False`
- `include` (list | None): Generate only for these groups, instead of the release's default selection. Default: `None`
- `exclude` (list | None): Leave these groups out of the release's default selection (or out of every problem with `all_groups`). Default: `None`
- `all_groups` (bool): Generate for every problem in the release, instead of its default selection. Default: `False`
- `max_prompt_chars` (int): A prompt longer than this many characters is not sent, and the sample counts as failed (`prompt_too_large`). `0` turns the check off. See [Answer format and long prompts](#answer-format-and-long-prompts). Default: `400000`

## Dataset

For more information about the dataset see [`DATASET_CARD.md`](DATASET_CARD.md).
For a full coverage map and ecosystem backlog see [`DOMAIN_MAP.md`](DOMAIN_MAP.md).

## License

The code in this repository is licensed under [Apache 2.0](LICENSE).

The dataset (everything under `data/`) is licensed under the [NVIDIA Evaluation
Dataset License Agreement](data/LICENSE). This license permits use of the dataset
**solely for evaluation and benchmarking of AI models**. In particular, the
dataset **may not be used for training AI models** (Section 3.1). You may publish
or otherwise disclose evaluation results.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for development instructions.
