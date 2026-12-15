# Changelog

## 2026.3

### Dataset

- **705 problems** (up from 591), now organized into 19 groups (up from 9). Every problem in 2026.2 is also in 2026.3
- Added **114 applied GPU engineering problems** in 10 new task-family groups — `llm` (23), `deep-learning` (17), `audio` (12), `data-graphs` (11), `hpc` (11), `classic-ml` (10), `recsys` (9), `vision-robotics` (9), `bio` (8), and `security` (4). Each is a full job from its field rather than an exercise in one CUDA API; most are **optimization** problems (make a correct starter faster), and each sets a required speedup over a reference implementation. They need a GPU with compute capability 10.0 or newer, and their speed targets are calibrated on the NVIDIA RTX PRO 6000 Blackwell Server Edition
- Introduced the **default selection**: the problems a run uses when it names no groups. 2026.3's default selection is the 139 problems in the 10 new groups plus `cutlass` and `cute-dsl`. The 566 problems in the other groups remain in the release and run with `--all_groups` (`--all-groups` for `harbor` and `compute_eval_harbor_export`) or `--include`. Releases before 2026.3 declare no default selection and still run every problem
- Defined the **ComputeEval score**: a model's result on a release's default selection, which is curated for each release to measure current GPU engineering ability at a practical cost. Results on other selections are not ComputeEval scores, and ComputeEval scores compare only within a release
- The default selection is declared in each release's `metadata.json` (`default_selection`), so changing it in a future release needs no harness update. On HuggingFace, a config named after a release (`default` for the current one) holds its default selection, as `--release` does in the harness, and a new `-all` config (`all` for the current release) holds every problem; `eval.yaml` gains matching `compute_eval_all` and `compute_eval_2026_3_all` tasks
- The current release is also published under `data/archive/<release>/`, and each release is tagged on HuggingFace
- A problem's group, and a release's default selection, never change once a release ships

### Evaluation Harness

- **Breaking:** commands load the release's default selection unless told otherwise. For 2026.3, pass `--all_groups` (or `--all-groups`) to run every problem, as earlier harnesses did
- Added `--include`, `--exclude`, and `--all-groups` to `compute_eval_harness harbor generate` and `harbor optimize`, and `--exclude` and `--all-groups` to `compute_eval_harbor_export` (whose `--group` is now also spelled `--include`). Added `all_groups` to `generate_samples`. `--exclude` now removes groups from the default selection, or from every problem with `--all-groups`
- Runs that do not use the default selection add `-all` or `-groups-<hash>` after the release in their output names. Solutions archives, evaluation output, Harbor telemetry, and exported tasks record how their problems were chosen, and `harbor --resume` refuses to mix selections
- If a release declares its default selection in a form the harness cannot read, `generate_samples` runs every problem and warns that the result is not a ComputeEval score; `harbor` and `compute_eval_harbor_export` stop before doing any work
- `--release` now always loads that exact release, even after a newer release ships. Previously, naming the current release loaded whatever was current at download time
- Omitting `--release` loads the current release
- Added `--hf_revision` (`--hf-revision` for `harbor` and `compute_eval_harbor_export`): pin the HuggingFace dataset to a commit hash, branch, or tag for bit-exact reproducibility
- The harness no longer has a built-in list of releases or groups, so it loads releases and groups published after it was installed
- `ReleaseVersion` is now an alias for `str`; its enum members (such as `ReleaseVersion.V2026_2`) are gone. Use release names such as `"2026-2"`
- `ValidGroup` now accepts any well-formed group name; the groups this version knows are listed in `KNOWN_GROUPS`
- `generate_samples` no longer loads `data/releases/<release>-problems.tar.gz` from the working directory in place of HuggingFace unless `problems_datapack_dir` is set
- Added `min_gpu_memory_gib`: a problem can declare the smallest total GPU memory its tests need. The evaluator and `compute_eval_harbor_export` skip it on a GPU with less, as they do for `compute_capability`; GPU detection now also reads each GPU's total memory
- Added **speed targets**: a problem can set `required_speedup` and refer to it in its prompt as `{{REQUIRED_SPEEDUP}}`. Graded solutions for such problems report `performance_status` and `performance_passed`, and evaluation output counts them under `performance_outcomes`, with or without `--profile_mode`. `passed` and pass@k still measure correctness only
- Solutions can delete context files: deletions are recorded in `deleted_files`, so evaluation and Harbor grading rebuild the same workspace. Solutions that write into or delete a hidden test's directory fail validation
- Harbor agent instructions now name the build command as the grader's and ask agents not to inspect private grader files or state
- Fixed concurrent access and a callback lifetime bug in the CUPTI profiler
- Added the `codex`, `grok-build`, `cursor-cli` and `pi` agents to `compute_eval_harness harbor`, each run from a CLI pinned in its `docker/harbor-agent` image stage, plus `--reasoning-effort` and `--api-style` (Pi custom endpoints)

### Generation

- **One-shot generation (`generate_samples`) now runs every problem, including the 2026.3 problems whose solutions span several files.** All problems share one prompt format, `compute-eval-full-file-v2` (was `compute-eval-full-file-v1`): the model returns one fenced block per file, labelled with its path. For single-file problems only the instruction, the system prompt and, for 112 problems, the order of context files change, and answers the v1 parser accepted still parse the same way. See [Answer format and long prompts](https://github.com/NVIDIA/compute-eval#answer-format-and-long-prompts)
- Large data files in `context/` are replaced in one-shot prompts by a one-line note (four 2026.3 problems)
- Added `max_prompt_chars` (default 400000). A prompt that is too long for it, or for the model's context window, becomes a failed sample with a `failure_reason` instead of stopping the run
- Added request settings `request_timeout`, `stream`, `max_retries`, `client_max_retries`, and an empty `stop` list. Their defaults keep requests unchanged
- Added `on_provider_error: record`: a request that fails for good becomes a failed sample, and rerunning with the same `--temp_dir` requests it again. The default, `abort`, still stops the run
- Added `record_metadata`, which stores model, request settings, token usage and timing with each answer
- Answers are saved as they arrive, so a stopped or killed run resumes without losing any
- The end-of-run summary counts parse results, output-limit stops, prompt failures and provider errors. Answers cut off without a length signal record `truncated_without_length_signal`
- Credentials in provider error messages are redacted

### Packaging

- Requires `tree-sitter-language-pack` 2.x
- Raised the minimum versions of `litellm` (1.104.0), `python-dotenv` (1.2.2), and `requests` (2.33.0) to clear known vulnerabilities
- Ships `SECURITY.md`

### Compatibility

- Harnesses up to 2026.2.1 cannot read data published from 2026.3 on, for any release. Upgrade to 2026.3 to keep running any release, including `--release 2026-2`

---

## 2026.2.1

Code-only release; no dataset changes.

### Evaluation Harness

- Added `compute_eval_harbor_export`: export problems as self-grading Harbor tasks
- Added `grader` target to `docker/Dockerfile.eval` for exported Harbor tasks
- Compute Sanitizer: clean runs on problems without the coverage report now pass with `target_coverage_confirmed: false` instead of `invalid`
- Fixed evaluator crash on a non-object sanitizer coverage report
- Clearer errors for missing source references

### Packaging

- `harbor` pinned to `0.25.0`

---

## 2026.2

### Dataset

- **591 problems** (up from 566), now organized into 9 domain groups (up from 7)
- Added **CUTLASS** group (10 problems): CUTLASS C++ templates, collectives, schedulers, epilogues, and integration patterns
- Added **CuTe DSL** group (15 problems): CuTe DSL layouts, tensors, copy/MMA atoms, pipelines, and custom kernels
- Introduced **repair** problems — 14 of the new problems supply a defective or under-performing implementation to fix, rather than a blank slate. Every prior problem is a generation task.
- The new groups pin their evaluation stack: CUDA Toolkit 13.1 with CUTLASS 4.6.1 (C++) and `nvidia-cutlass-dsl` 4.6.1 (Python)

### Evaluation Harness

- Added an opt-in **Compute Sanitizer** gate (`--sanitizer_mode`): run `memcheck`, `racecheck`, `synccheck`, and `initcheck` — individually, as a subset, or `all` — before benchmarking. Disabled by default. Any finding, including racecheck warnings, fails the gate; every selected tool still runs so the graded result carries a complete diagnostic record. Results are reported per-solution in a new `sanitizer_result` field on graded solutions.
- Sanitizer runs require the problem's held-out test to confirm it exercised the intended workload, via the `COMPUTE_EVAL_SANITIZER_REPORT` / `COMPUTE_EVAL_SANITIZER_TOKEN` side channel. Problems that do not implement it report `invalid` rather than a false clean result: their correctness result is preserved, but benchmarking is blocked.
- Added the optional `base_image` field to problem specs: a problem can name the container image it is evaluated in, overriding the default. Honored by the Podman evaluator; ignored by the local evaluator.
- Replaced the Docker evaluator with **Podman** (`--mode=podman`, the recommended mode)
- Fixed CUPTI profiler under-counting of kernels in anonymous namespaces
- Restructured for PyPI: split `eval` / `gen` extras, moved evaluation code under `compute_eval/evaluation/`
- Ship a pure-Python wheel; the CUPTI profiler is now built on demand
- Default evaluation image resolves to `localhost/compute-eval:<CTK_VERSION>`

### Packaging

- **Breaking:** minimum Python is now **3.12** (was 3.10)
- New CLI entry points: `compute_eval_generate`, `compute_eval_harness`, and
  `compute_eval_build_profiler` (previously a single `compute_eval` command)

### Generation

- Added **agent-based generation**: `compute_eval_harness harbor generate` runs a coding agent
  (`claude-code` or `opencode`) against each problem in a sandboxed container, so the model can read
  files, compile, and iterate rather than answering a single prompt. Per-run token usage and full
  agent trajectories are written alongside the solutions datapack.
- Added `harbor optimize`, which starts the agent from the known-good baseline solution with full
  problem context and scores it on speedup rather than initial correctness
- Replaced the zero-shot generator with a unified few-shot/zero-shot generator. `compute_eval_generate`
  is retained as a zero-shot alias; `compute_eval_harness` adds `--num_shots` / `--demonstrations_dir`,
  raw text-completion endpoints (`--api_mode completion`), and custom stop sequences.

---

## 2026.1

### Dataset

- **566 problems** (up from 405), now organized into 7 domain groups
- Added **cuDNN** group (113 problems): convolutions, attention, matmul, normalization via cuDNN Graph API
- Added **CUDA Python** support with the **cutile** group (48 problems): tile-based kernels for matmul, attention, normalization, and element-wise ops (SM 10.0+)
- Introduced **problem groups** as a first-class concept — every problem now belongs to exactly one domain group

### Performance Measurement

- Added performance benchmarking as a new evaluation dimension alongside functional correctness
- Problems can now declare a `benchmark_command` for GPU workload profiling and a `baseline_solution` for speedup comparison — 499 of 566 problems ship with performance workloads
- New `timing_mode` field with 5 extraction strategies: `process`, `kernels`, `region` (NVTX), `gpu`, and `custom` (self-reported)
- CUPTI and Nsight Compute (`ncu`) profiler backends, selectable via `--profile_mode`
- Performance data model: `PerformanceMetrics`, `KernelMetrics`, `NvtxRangeMetrics`, `MemoryTransferMetrics` with SM/DRAM throughput tracking
- GPU isolation: concurrent workers are assigned to individual GPUs to avoid contention during profiling
- NVTX injection for reliable capture of default domain-scoped ranges
- NCU profiler tuned with `--set none` and `--clock-control boost` for lighter, more consistent metric collection

### Evaluation Harness

- Added `--include` / `--exclude` flags to filter problems by group during generation
- Added `--release` parameter to `evaluate_functional_correctness` (release version is now explicit rather than inferred)
- `solutions_datapack` now accepts a directory of datapacks for batch evaluation of multiple models at once
- Benchmark error handling: failures in baseline or solution benchmarking are tracked and reported per-solution
- `results_file` parameter removed; output filenames are now auto-generated per datapack

---

## 2025.3

### Dataset

- **405 problems** (up from 231)
- Added **mathlibs** group (101 problems): cuSPARSE, cuSOLVER, cuFFT, cuRAND
- Expanded **cublas** group from 8 to 81 problems

### Evaluation Harness

- Major rewrite: migrated from loose JSONL files to versioned **datapacks** (`.tar.gz` archives with `metadata.json` and `problems.jsonl`)
- Introduced structured data model with Pydantic-based problem and solution schemas
- Added `source_references` validation: problems can declare required API calls, types, or language constructs that solutions must use, verified statically via tree-sitter grammar-based symbol matching (complements functional correctness testing)
- Added Docker-based evaluation mode (`--mode=docker`) with automatic CUDA container image selection
- Added local evaluation mode (`--mode=local`)
- Added per-group metrics reporting in evaluation output
- Migrated from Poetry to uv for package management
- Added Dockerfile for containerized evaluation

---

## 2025.2

### Dataset

- **231 problems** (up from 127)
- Expanded **cuda-kernels** group from 59 to 114 problems
- Expanded **cccl** group from 49 to 80 problems
- Expanded **cuda-runtime** group from 18 to 29 problems
- Added initial **cublas** problems (8)

### Evaluation Harness

- Refactored data loading and generation pipeline
- Improved prompt formatting

---

## 2025.1

Initial public release.

### Dataset

- **127 problems** across 4 groups: cuda-kernels (59), cccl (49), cuda-runtime (18), cublas (1)
- All problems are CUDA C++ code generation tasks
- Each problem includes a prompt, context files, held-out test harness, and reference solution

### Evaluation Harness

- Solution generation via OpenAI-compatible APIs (including NVIDIA NIM)
- Functional correctness evaluation with pass@k metrics
- YAML configuration file support
