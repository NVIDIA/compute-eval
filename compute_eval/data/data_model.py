# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Portions of this file from human-eval (https://github.com/openai/human-eval/).
#
# The MIT License
#
# Copyright (c) OpenAI (https://openai.com)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

import math
import re
from enum import Enum
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    computed_field,
    model_serializer,
    model_validator,
)

from compute_eval.data.metrics_data_model import PerformanceMetrics, ProcessTimingMode, TimingModes

PROBLEM_SCHEMA_VERSION = 2
SOLUTION_SCHEMA_VERSION = 1
REQUIRED_SPEEDUP_PLACEHOLDER = "{{REQUIRED_SPEEDUP}}"


#: A dataset release name, such as ``"2026-2"``. The harness deliberately keeps
#: no list of releases: the published dataset is the source of truth for which
#: releases exist and which one is current, so a harness never has to be
#: updated just because a new dataset release shipped. Problems may name
#: releases this harness has never heard of.
ReleaseVersion = str

#: Pseudo-release for the unreleased authoring tree: every problem, released or not.
INTERNAL_RELEASE: ReleaseVersion = "internal"


def validate_release_name(release: str) -> ReleaseVersion:
    """Return ``release`` if it is shaped like a release name (``YYYY-N``) or ``internal``.

    A format check for authoring tools, which catches typos when tagging problems.
    It cannot say whether a release has been published; only the dataset knows that.
    """
    if release != INTERNAL_RELEASE and re.fullmatch(r"\d{4}-\d+", release) is None:
        raise ValueError(f"Invalid release name {release!r}: expected YYYY-N (such as 2026-2) or {INTERNAL_RELEASE!r}")
    return release


class SourceFile(BaseModel):
    path: str
    content: str


#: The groups this harness knows about. Each problem belongs to exactly one group,
#: and a problem's group never changes once it has shipped in a release.
#:
#: - cuda-runtime: CUDA Runtime & Execution Model (kernel launch, memory management,
#:   streams, events, CUDA Graphs, cluster launch, occupancy)
#: - cuda-kernels: CUDA Kernel Programming (shared memory, warp intrinsics, reductions,
#:   stencils, tensor cores, cooperative groups, applied GPU computation)
#: - cccl: CCCL (CUDA C++ Core Libraries) - Thrust, CUB, and libcu++
#: - cublas: cuBLAS - Dense linear algebra (BLAS levels 1-3, extensions)
#: - mathlibs: Math Libraries - cuSPARSE, cuSOLVER, cuFFT, cuRAND
#: - cutile: cuTile - Tile-based programming with cuTile kernels and patterns
#: - cutlass: CUTLASS C++ templates, collectives, schedulers, and integrations
#: - cute-dsl: Python CuTe DSL layouts, tensors, atoms, and kernels
#: - cudnn: cuDNN - Deep Neural Network library (convolutions, pooling,
#:   normalization, activations using cuDNN Graph API)
#:
#: Task-family groups, used by applied problems (first in release 2026.3). They name the
#: kind of job a problem is, not the CUDA API it uses:
#:
#: - llm: language-model serving, decoding, sampling, KV cache, adapters, tokenizers
#: - deep-learning: neural-network training pieces (losses, layers, optimizers)
#: - recsys: recommendation, ranking, ads and retrieval
#: - classic-ml: clustering, trees, Gaussian processes, MCMC, filters, statistics
#: - audio: speech, audio and array signal processing
#: - vision-robotics: vision, point clouds, ray tracing, perception, collision, dynamics
#: - bio: genomics, sequence search and protein work
#: - hpc: scientific and numerical simulation (physics, imaging, chemistry, quantum)
#: - security: cryptography and rule or pattern matching for security alerts
#: - data-graphs: graph analytics, database-style aggregation and joins, geospatial
KNOWN_GROUPS: tuple[str, ...] = (
    "cuda-runtime",
    "cuda-kernels",
    "cccl",
    "cublas",
    "mathlibs",
    "cutile",
    "cutlass",
    "cute-dsl",
    "cudnn",
    "llm",
    "deep-learning",
    "recsys",
    "classic-ml",
    "audio",
    "vision-robotics",
    "bio",
    "hpc",
    "security",
    "data-graphs",
)

#: Names that can never be groups: the HuggingFace dataset uses them as config names.
RESERVED_GROUP_NAMES = frozenset({"all", "default"})


def validate_group_name(group: str) -> str:
    """Return ``group`` if it is shaped like a group name (lowercase words joined by hyphens).

    Like release names, groups are an open set: a dataset published after this
    harness may use groups it has never heard of, and loading them must not fail.
    Authoring tools check new problems against KNOWN_GROUPS instead.
    """
    if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", group) is None:
        raise ValueError(
            f"Invalid group name {group!r}: expected lowercase words joined by hyphens, such as cuda-kernels"
        )
    if group in RESERVED_GROUP_NAMES:
        raise ValueError(f"{group!r} is reserved and cannot be a group name")
    return group


#: A problem group, such as ``"cuda-kernels"``. Any well-formed name is accepted.
ValidGroup = Annotated[str, AfterValidator(validate_group_name)]


class Metadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    difficulty: str | None = None
    tags: list[str] = Field(default_factory=list)
    releases: list[ReleaseVersion] = Field(default_factory=list)

    do_not_release: bool = Field(default=False)


class SourceReferences(BaseModel):
    """Model for source references with any/all semantics.

    Can be:
    - {'any': ['ref1', 'ref2']} - at least one reference must be present
    - {'all': ['ref1', 'ref2']} - all references must be present
    - {'any': ['ref1', 'ref2'], 'all': ['ref3', 'ref4']} - combined logic:
        ALL references in 'all' must be present AND at least ONE from 'any' must be present
    """

    any: list[str] | None = None
    all: list[str] | None = None

    @model_validator(mode="after")
    def validate_at_least_one_key(self):
        if self.any is None and self.all is None:
            raise ValueError("Must specify at least one of 'any' or 'all' in source_references")
        return self


class Problem(BaseModel):
    type: Literal["cuda_cpp", "cuda_python"]
    schema_version: int = Field(default=PROBLEM_SCHEMA_VERSION)

    task_id: str
    date: str
    prompt: str
    metadata: Metadata
    group: ValidGroup

    context_files: list[SourceFile] = Field(default_factory=list)
    test_files: list[SourceFile] = Field(default_factory=list)

    source_references: str | list[str] | SourceReferences | None = None

    build_command: str | None = None
    test_command: str
    benchmark_command: str | None = None

    #: Optional fully-qualified container image to evaluate this problem in
    #: (e.g. "nvcr.io/nvidia/cuda:13.0.1-devel-ubuntu24.04"). When set, the
    #: PodmanEvaluator runs build/test/benchmark inside this image instead of
    #: the default compute-eval image. Local evaluators ignore this field.
    #: Defaults to None (use the standard compute-eval image).
    base_image: str | None = None

    timing_mode: TimingModes = Field(
        default_factory=ProcessTimingMode, description="Method for extracting performance timing from metrics"
    )

    min_cuda_toolkit: str | None = None
    compute_capability: str | None = Field(default="8.0")
    requires_datacenter_gpu: bool = Field(default=False)
    #: Smallest total GPU memory (GiB) the problem's tests need. The evaluator skips the problem on a GPU
    #: with less memory, like a GPU below compute_capability. None means no requirement.
    min_gpu_memory_gib: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    timeout_seconds: float | None = None
    required_speedup: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    baseline_solution: Annotated["FileSolution | PatchSolution", Field(discriminator="type")] | None = None

    @model_validator(mode="before")
    @classmethod
    def _upgrade_to_concrete(cls, data):
        if isinstance(data, cls) or cls is not Problem:
            return data

        adapter = TypeAdapter(Annotated[CudaCppProblem | CudaPythonProblem, Field(discriminator="type")])
        return adapter.validate_python(data)

    @model_validator(mode="after")
    def _validate_prompt_speedup(self):
        if REQUIRED_SPEEDUP_PLACEHOLDER in self.prompt and self.required_speedup is None:
            raise ValueError("The REQUIRED_SPEEDUP prompt placeholder needs required_speedup")
        return self

    def render_prompt(self) -> str:
        """Fill the optional speed target placeholder without interpreting code braces."""
        if REQUIRED_SPEEDUP_PLACEHOLDER not in self.prompt:
            return self.prompt
        if self.required_speedup is None:
            raise ValueError("The REQUIRED_SPEEDUP prompt placeholder needs required_speedup")
        target = str(self.required_speedup).removesuffix(".0")
        return self.prompt.replace(REQUIRED_SPEEDUP_PLACEHOLDER, target)

    @model_serializer(mode="wrap", when_used="json")
    def _serialize_model(self, serializer, info):
        """Normalize source_references field for consistent serialization to HuggingFace datasets."""
        data = serializer(self)

        # Normalize source_references to a consistent format for HuggingFace dataset compatibility
        if "source_references" in data and data["source_references"] is not None:
            source_ref = self.source_references

            # Convert to normalized dict format with 'any' and 'all' keys
            normalized = {"any": None, "all": None}

            if isinstance(source_ref, str):
                # Single string -> treat as 'all' (must be present)
                normalized["all"] = [source_ref]
            elif isinstance(source_ref, list):
                # List of strings -> treat as 'all' (all must be present)
                normalized["all"] = source_ref
            elif isinstance(source_ref, SourceReferences):
                # Already in SourceReferences format
                normalized["any"] = source_ref.any
                normalized["all"] = source_ref.all

            data["source_references"] = normalized

        return data


class CudaCppProblem(Problem):
    type: Literal["cuda_cpp"] = "cuda_cpp"


class CudaPythonProblem(Problem):
    type: Literal["cuda_python"] = "cuda_python"


class Solution(BaseModel):
    model_config = ConfigDict(extra="allow")
    schema_version: int = Field(default=SOLUTION_SCHEMA_VERSION)

    type: Literal["file", "patch"]
    task_id: str

    @model_validator(mode="before")
    @classmethod
    def _upgrade_to_concrete(cls, data):
        if isinstance(data, cls) or cls is not Solution:
            return data

        adapter = TypeAdapter(Annotated[FileSolution | PatchSolution, Field(discriminator="type")])
        return adapter.validate_python(data)


class FileSolution(Solution):
    type: Literal["file"] = "file"

    files: list[SourceFile] = Field(default_factory=list)
    # Removed context paths. Older solution archives default to no deletions.
    deleted_files: list[str] = Field(default_factory=list)


class PatchSolution(Solution):
    type: Literal["patch"] = "patch"

    patch: str


class SanitizerTool(str, Enum):
    MEMCHECK = "memcheck"
    RACECHECK = "racecheck"
    SYNCCHECK = "synccheck"
    INITCHECK = "initcheck"


class SanitizerStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    INVALID = "invalid"


class SanitizerToolResult(BaseModel):
    tool: SanitizerTool
    status: SanitizerStatus
    command: str
    return_code: int
    timed_out: bool
    wall_seconds: float
    target_coverage_confirmed: bool
    reason: str | None = None
    target_output: str
    raw_log: str | None = None
    raw_log_sha256: str | None = None


class SanitizerResult(BaseModel):
    status: SanitizerStatus
    selected_tools: list[SanitizerTool]
    tool_results: list[SanitizerToolResult]
    reason: str | None = None
    post_test_output: str | None = None
    post_test_return_code: int | None = None
    post_test_timed_out: bool = False


class GradedSolution(BaseModel):
    # Preserve invalid timing evidence when saved; JSON null would look unmeasured on reload.
    model_config = ConfigDict(ser_json_inf_nan="strings")

    task_id: str
    passed: bool
    skipped: bool
    solution: Solution
    problem: Problem
    build_output: str | None = None
    test_output: str | None = None
    benchmark_output: str | None = None
    solution_metrics: PerformanceMetrics | None = None
    solution_time: float | None = None
    baseline_metrics: PerformanceMetrics | None = None
    baseline_time: float | None = None
    speedup: float | None = None
    sanitizer_result: SanitizerResult | None = None

    @computed_field
    @property
    def performance_status(
        self,
    ) -> Literal["not_measured", "invalid", "correctness_failed", "below_target", "target_met"] | None:
        """Judge an explicit speed target without changing correctness in ``passed``.

        Timing comes from the task's benchmark and checker; this does not validate
        which work was timed. Missing or failed measurements are not below-target results.
        """
        if self.problem.required_speedup is None:
            return None
        if self.skipped:
            return "not_measured"
        if not self.passed:
            return "correctness_failed"
        if self.benchmark_output is not None or (
            self.sanitizer_result is not None and self.sanitizer_result.status != SanitizerStatus.PASSED
        ):
            return "invalid"
        if self.solution_time is None or self.baseline_time is None:
            return "not_measured"
        if any(not math.isfinite(t) or t <= 0 for t in (self.solution_time, self.baseline_time)):
            return "invalid"
        speedup = self.baseline_time / self.solution_time
        if not math.isfinite(speedup) or speedup <= 0:
            return "invalid"
        return "target_met" if speedup >= self.problem.required_speedup else "below_target"

    @computed_field
    @property
    def performance_passed(self) -> bool | None:
        """Combined correctness and target success, or None for tasks without a target."""
        status = self.performance_status
        return None if status is None else status == "target_met"

    @property
    def sm_throughput(self) -> float | None:
        """Get average SM throughput from performance metrics."""
        if self.solution_metrics is None:
            return None
        return self.solution_metrics.get_average_sm_throughput()

    @property
    def dram_throughput(self) -> float | None:
        """Get average DRAM throughput from performance metrics."""
        if self.solution_metrics is None:
            return None
        return self.solution_metrics.get_average_dram_throughput()

    @property
    def baseline_sm_throughput(self) -> float | None:
        """Get average SM throughput from baseline performance metrics."""
        if self.baseline_metrics is None:
            return None
        return self.baseline_metrics.get_average_sm_throughput()

    @property
    def baseline_dram_throughput(self) -> float | None:
        """Get average DRAM throughput from baseline performance metrics."""
        if self.baseline_metrics is None:
            return None
        return self.baseline_metrics.get_average_dram_throughput()

    @model_validator(mode="before")
    @classmethod
    def _upgrade_nested_union(cls, data):
        if "problem" in data and data["problem"] is not None:
            problem_adapter = TypeAdapter(Annotated[CudaCppProblem | CudaPythonProblem, Field(discriminator="type")])
            data["problem"] = problem_adapter.validate_python(data["problem"])
        if "solution" in data and data["solution"] is not None:
            solution_adapter = TypeAdapter(Annotated[FileSolution | PatchSolution, Field(discriminator="type")])
            data["solution"] = solution_adapter.validate_python(data["solution"])
        return data


Problem.model_rebuild()
CudaCppProblem.model_rebuild()
CudaPythonProblem.model_rebuild()
