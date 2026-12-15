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

import itertools
import json
import math
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Literal

import numpy as np
import tqdm

from compute_eval.data.data_model import (
    INTERNAL_RELEASE,
    PROBLEM_SCHEMA_VERSION,
    SOLUTION_SCHEMA_VERSION,
    FileSolution,
    GradedSolution,
    Problem,
    ReleaseVersion,
    Solution,
    ValidGroup,
)
from compute_eval.data.data_pack import SolutionDatapack, open_problem_datapack
from compute_eval.data.utils import write_graded_solutions
from compute_eval.evaluation.execution import evaluate_solutions
from compute_eval.evaluation.sanitizer import parse_sanitizer_mode

WARNING_MSG = """===================
     WARNING
===================

You are about to execute untrusted code. This is a security risk.
Please ensure you understand the implications before proceeding.

To proceed, you must explicitly set mode to either 'podman' or 'local'.
"""


def geometric_mean(values: list[float]) -> float:
    """
    Calculate geometric mean using log-space to avoid overflow.

    Args:
        values: List of positive float values

    Returns:
        Geometric mean of the values, or 0.0 if empty list
    """
    if not values:
        return 0.0
    log_sum = sum(math.log(v) for v in values if v > 0)
    return math.exp(log_sum / len(values))


def estimate_pass_at_k(
    num_samples: int | list[int] | np.ndarray,
    num_correct: list[int] | np.ndarray,
    k: int,
) -> np.ndarray:
    """
    Estimates pass@k of each problem and returns them in an array.

    Args:
        num_samples: Number of samples for each problem
        num_correct: Number of correct samples for each problem
        k: The k value for pass@k calculation

    Returns:
        Array of pass@k estimates for each problem
    """
    if k <= 0:
        raise ValueError("k must be positive")

    def estimator(n: int, c: int, k: int) -> float:
        """
        Calculates 1 - comb(n - c, k) / comb(n, k).
        """
        if n - c < k:
            return 1.0
        return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))

    if isinstance(num_samples, int):
        num_samples_it = itertools.repeat(num_samples, len(num_correct))
    else:
        assert len(num_samples) == len(num_correct)
        num_samples_it = iter(num_samples)

    return np.array([estimator(int(n), int(c), k) for n, c in zip(num_samples_it, num_correct, strict=False)])


def _empty_solution(task_id: str, datapack_name: str) -> FileSolution:
    """Build an empty FileSolution placeholder for a (datapack, problem) pair
    that has no real solution.

    The evaluator's _validate_solution() rejects a solution with no files, so
    this placeholder flows through as a normal validation failure — yielding
    GradedSolution(passed=False, skipped=False, ...) with no special handling
    needed downstream. ``datapack_name`` is set the same way the
    SolutionDatapack reader sets it on real solutions, so per-datapack
    grouping in metrics_by_group works unchanged.
    """
    placeholder = FileSolution(task_id=task_id, files=[])
    placeholder.datapack_name = datapack_name  # type: ignore[attr-defined]
    return placeholder


def evaluate_functional_correctness(
    release: ReleaseVersion | None,
    solutions_datapack: str,
    problems_source: str | None = None,
    hf_revision: str | None = None,
    mode: Literal["podman", "local"] | None = None,
    profile_mode: str | None = None,
    k: tuple[int] | int = 1,
    n_workers: int = 4,
    check_source_references: bool = True,
    skip_missing: bool = False,
    sanitizer_mode: str | list[str] | None = "none",
):
    """
    Evaluates the functional correctness of generated solutions and writes results.

    Args:
        release (ReleaseVersion | None): The release to evaluate solutions for, such as "2026-2". None means
            the current release on HuggingFace (or every problem, for a directory problems_source). The
            solutions datapacks must have been generated for the release that loads.
        solutions_datapack (str): Path to a directory holding solutions datapacks or a single solutions datapack to evaluate.
        problems_source (str | None): Where to load problems from. When None (default), problems are loaded from
            HuggingFace (nvidia/compute-eval). A path ending in '.tar.gz' opens that datapack directly.
            Any other path is treated as a directory of YAML problem specs.
        hf_revision (str | None): Pin the HuggingFace dataset to this commit hash, branch, or tag. Power-user
            option for bit-exact reproducibility; only used when problems_source is None.
        mode (Literal["podman", "local"] | None): Evaluation execution mode. Must be set to 'podman' or 'local' to allow execution.
        profile_mode (str | None): Profiling mode for performance analysis of problems that support it. Can be 'cupti', 'ncu', or none.
        k (Tuple[int] | int): Tuple of k values for evaluation or single k value (default: 1).
        n_workers (int): Number of worker threads.
        check_source_references (bool): If False, skip source reference validation. Defaults to True.
        skip_missing (bool): If True, grade only problems that have a solution in the datapack, rather
            than counting a problem with no solution as a failure. Defaults to False.
        sanitizer_mode (str | list[str] | None): Compute Sanitizer selector. Use 'none', 'all', one tool, a comma-separated subset, or a YAML list.

    Raises:
        RuntimeError: If mode is not specified.
        ValueError: If schema versions do not match or required data is missing.
    """
    if not mode:
        raise RuntimeError(WARNING_MSG)

    sanitizer_tools = parse_sanitizer_mode(sanitizer_mode)
    normalized_sanitizer_mode = ",".join(tool.value for tool in sanitizer_tools) or "none"

    k_vals = [k] if isinstance(k, int) else list(k)

    if os.path.isdir(solutions_datapack):
        # If a directory is provided for datapacks, find all files that match the *-solutions.tar.gz pattern
        datapacks = [
            f"{solutions_datapack}/{f}" for f in os.listdir(solutions_datapack) if f.endswith("-solutions.tar.gz")
        ]
        if not datapacks:
            raise ValueError(f"No solutions datapacks found in directory {solutions_datapack}.")
    else:
        datapacks = [solutions_datapack]

    solutions = []
    groups = None
    # How each solutions archive chose its problems (None before 2026.3).
    selections: list[dict[str, Any] | None] = []
    solution_releases: dict[str, ReleaseVersion] = {}
    for path in datapacks:
        with SolutionDatapack(path) as datapack:
            solution_releases[path] = datapack.metadata.release
            if release is not None and datapack.metadata.release != release:
                raise ValueError(
                    f"Solutions datapack release {datapack.metadata.release} does not match expected release {release} for datapack {path}."
                )

            print(f"Reading solutions from {path}...")
            solutions.extend(datapack.read_items())

            selections.append(datapack.metadata.selection)
            if groups is None:
                groups = datapack.metadata.groups
            elif set(groups) != set(datapack.metadata.groups):
                raise ValueError(
                    f"Solutions datapack {path} has groups {datapack.metadata.groups} which do not match groups {groups} from previous datapacks. Ensure all datapacks have the same groups or specify a single datapack to evaluate."
                )

            # Verify that all solutions are for the current schema version
            if any(s.schema_version != SOLUTION_SCHEMA_VERSION for s in solutions):
                raise ValueError(
                    f"One or more solutions in {path} do not match the expected schema version {SOLUTION_SCHEMA_VERSION}."
                )

    # Evaluate exactly the groups the solutions were generated for, never the release's
    # default selection: a problem loaded without a solution is graded as a failure.
    problems_ctx = open_problem_datapack(
        release, problems_source, hf_revision=hf_revision, include=groups, all_groups=not groups
    )

    with problems_ctx as datapack:
        print("Reading problems...")
        problems = list(datapack.read_items())

        if release is None and datapack.metadata.release != INTERNAL_RELEASE:
            loaded_release = datapack.metadata.release
            for path, solution_release in solution_releases.items():
                if solution_release != loaded_release:
                    raise ValueError(
                        f"Solutions datapack {path} is for release {solution_release}, but no release was "
                        f"specified and the current release is {loaded_release}. Pass "
                        f"--release={solution_release} to evaluate it against the problems it was generated for."
                    )

        if len(problems) == 0:
            raise ValueError(
                f"No valid problems found using groups '{groups}'. "
                "Check that any group names are correct and that the problems datapack contains problems for these groups."
            )

        keyed_problems: dict[str, Problem] = {p.task_id: p for p in problems}

        # Verify that all problems are for the current schema version
        if any(p.schema_version != PROBLEM_SCHEMA_VERSION for p in keyed_problems.values()):
            raise ValueError(f"One or more problems do not match the expected schema version {PROBLEM_SCHEMA_VERSION}.")

    # Index solutions by datapack, then by task_id, for problem-driven lookup below.
    solutions_by_datapack: dict[str, dict[str, list[Solution]]] = defaultdict(lambda: defaultdict(list))
    for solution in solutions:
        if solution.task_id not in keyed_problems:
            # Stale task_id (e.g. synth harness emits ids that no longer exist,
            # or a solutions datapack covers more groups than this evaluation).
            print(f"No problem found for task_id {solution.task_id} in the problems datapack.")
            continue
        solutions_by_datapack[solution.datapack_name][solution.task_id].append(solution)

    # Check the generated solutions against test suites. Iterate problem-first:
    # for each problem, gather solutions across all datapacks; substitute an
    # empty FileSolution for any (datapack, problem) pair with no entry.
    # _validate_solution() rejects an empty `files` list, so the evaluator
    # emits a failed GradedSolution naturally — making "the model produced no
    # solution" a first-class failure mode counted against pass@k without any
    # metric-layer awareness of missing solutions. Solutions for the same task
    # across multiple datapacks are evaluated together so the (potentially
    # expensive) baseline is computed once per problem.
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = []
        for problem in tqdm.tqdm(problems):
            # With skip_missing, a problem no datapack attempted is dropped
            # entirely rather than graded as a failure via an empty solution.
            if skip_missing and not any(problem.task_id in by_task for by_task in solutions_by_datapack.values()):
                continue
            problem_solutions: list[Solution] = []
            for datapack_name, by_task in solutions_by_datapack.items():
                problem_solutions.extend(
                    by_task.get(problem.task_id) or [_empty_solution(problem.task_id, datapack_name)]
                )
            future = executor.submit(
                evaluate_solutions,
                problem=problem,
                solutions=problem_solutions,
                eval_mode=mode,
                profile_mode=profile_mode,
                check_source_references=check_source_references,
                sanitizer_mode=normalized_sanitizer_mode,
            )
            futures.append(future)

        results: list[GradedSolution] = []
        for future in tqdm.tqdm(as_completed(futures), total=len(futures)):
            results.extend(future.result())

    # Now that we've graded all solutions we want to break back out to report on each solution datapack.
    graded_by_datapack: dict[str, list[GradedSolution]] = defaultdict(list)
    for result in results:
        graded_by_datapack[result.solution.datapack_name].append(result)

    for name, results in graded_by_datapack.items():
        pass_at_k = estimate_metrics(results, k_vals)

        # Calculate per-group metrics
        metrics_by_group = estimate_metrics_by_group(results, k_vals)

        # Explicit targets must report missing/failed measurements even without a profiler.
        report_performance = profile_mode or any(r.problem.required_speedup is not None for r in results)
        performance_metrics = estimate_performance_metrics(results) if report_performance else None

        write_metrics(
            results,
            pass_at_k,
            f"{name}-graded-solutions.jsonl",
            performance_metrics,
            groups,
            metrics_by_group,
            # Reported only when every archive agrees, so a score is never mislabeled.
            selections[0] if selections and all(s == selections[0] for s in selections) else None,
        )


def estimate_metrics(results: list[GradedSolution], k_vals: list[int]) -> dict[str, float]:
    """
    Estimates the metrics for the given solutions.

    Args:
        results (List[GradedSolution]): List of graded solutions
        k_vals (List[int]): List of k values for evaluation.

    Returns:
        Dict[str, float]: A dictionary containing the estimated metrics.
    """
    # Calculate pass@k.
    total, correct = [], []

    # Group results by task_id
    results_by_task = defaultdict(list)
    for result in results:
        results_by_task[result.solution.task_id].append(result)

    skipped = 0
    for _, task_results in results_by_task.items():
        if all(r.skipped for r in task_results):
            skipped += 1
            continue
        total.append(len(task_results))
        correct.append(sum(r.passed for r in task_results))
    total = np.array(total)
    correct = np.array(correct)

    # Count of problems actually evaluated (not skipped)
    evaluated_problem_count = len(total)

    return {
        "skipped": float(skipped),
        "evaluated_problem_count": evaluated_problem_count,
        **{f"pass@{k}": estimate_pass_at_k(total, correct, k).mean() for k in k_vals if (total >= k).all()},
    }


def estimate_metrics_by_group(
    results: list[GradedSolution],
    k_vals: list[int],
) -> dict[str, dict[str, float]]:
    """
    Estimates metrics grouped by problem category.

    Args:
        results: List of graded solutions
        k_vals: List of k values for pass@k calculation

    Returns:
        Dictionary mapping group name to metrics dict
    """
    # Group by problem.group
    results_by_group = defaultdict(list)
    for result in results:
        results_by_group[result.problem.group].append(result)

    group_metrics = {}
    for group, group_results in results_by_group.items():
        # Group results by task_id within this group
        results_by_task = defaultdict(list)
        for result in group_results:
            results_by_task[result.solution.task_id].append(result)

        skipped = 0
        total, correct = [], []

        for _, task_results in results_by_task.items():
            if all(r.skipped for r in task_results):
                skipped += 1
                continue
            total.append(len(task_results))
            correct.append(sum(r.passed for r in task_results))

        total = np.array(total)
        correct = np.array(correct)
        evaluated_problem_count = len(total)

        group_metrics[group] = {
            "skipped": float(skipped),
            "evaluated_problem_count": evaluated_problem_count,
            **{
                f"pass@{k}": estimate_pass_at_k(total, correct, k).mean()
                for k in k_vals
                if len(total) > 0 and (total >= k).all()
            },
        }

    return group_metrics


def write_metrics(
    results: list[GradedSolution],
    pass_at_k: dict[str, float],
    results_file: str,
    performance_metrics: dict[str, Any] | None = None,
    groups: list[ValidGroup] | None = None,
    metrics_by_group: dict[str, dict[str, float]] | None = None,
    selection: dict[str, Any] | None = None,
) -> None:
    """
    Writes the metrics to a file and prints consolidated output.

    Args:
        results (list[EvaluatedSample]): List of evaluated samples.
        pass_at_k (Dict[str, float]): Pass@k metrics.
        results_file (str): Path to the output results file.
        performance_metrics (dict[str, Any] | None): Performance metrics.
        groups (list[ValidGroup] | None): List of groups evaluated or None.
        selection (dict | None): How the solutions' problems were chosen, such as the
            release's default selection; None when not recorded.

    Returns:
        None
    """
    # Finally, save the results in one file:
    print(f"Writing results to {results_file}...")
    write_graded_solutions(results_file, results)

    # Total problems attempted (including skipped)
    total_problem_count = len(set(r.solution.task_id for r in results))

    # Extract evaluated_problem_count from pass_at_k metrics (not skipped problems)
    evaluated_problem_count = int(pass_at_k.pop("evaluated_problem_count", total_problem_count))

    # Output structured JSON to stdout
    output: dict[str, Any] = {
        "pass_at_k": {k: float(v) for k, v in pass_at_k.items()},
        "total_problem_count": total_problem_count,
        "evaluated_problem_count": evaluated_problem_count,
    }

    if groups is not None:
        output["groups"] = groups

    if selection is not None:
        output["selection"] = selection

    if metrics_by_group is not None:
        output["metrics_by_group"] = metrics_by_group

    if performance_metrics:
        output.update(performance_metrics)

    print(json.dumps(output, indent=2))


def estimate_performance_metrics(results: list[GradedSolution]) -> dict[str, dict[str, float | int]]:
    """
    Estimates performance metrics for the given solutions.

    Args:
        results (list[GradedSolution]): List of graded solutions.

    Returns:
        dict[str, dict[str, float | int]]: A dictionary containing performance metrics.
    """

    # For explicit targets, only successful measurements belong in timing aggregates.
    # Keep the legacy aggregate behavior for tasks without a target.
    measured_results = [
        r
        for r in results
        if r.problem.required_speedup is None or r.performance_status in ("below_target", "target_met")
    ]

    def get_valid_values(field_getter) -> list[float]:
        """Extract valid (passed, non-null, non-NaN) values from results."""
        # noinspection PyUnboundLocalVariable
        return [
            value
            for r in measured_results
            if r.passed and (value := field_getter(r)) is not None and not math.isnan(value)
        ]

    # Collect valid metrics
    valid_solution_times = get_valid_values(lambda r: r.solution_time)
    valid_sm_throughputs = get_valid_values(lambda r: r.sm_throughput)
    valid_dram_throughputs = get_valid_values(lambda r: r.dram_throughput)
    valid_speedups = get_valid_values(
        lambda r: r.speedup if r.problem.required_speedup is None else r.baseline_time / r.solution_time
    )

    # Count invalid/skipped
    invalid_count = (
        len(results)
        - len(measured_results)
        + sum(1 for r in measured_results if not r.passed or r.solution_time is None)
    )

    metrics: dict[str, Any] = {
        "performance_analysis": {
            "invalid_skipped": invalid_count,
            "avg_solution_time_ms": (
                sum(valid_solution_times) / len(valid_solution_times) if valid_solution_times else 0.0
            ),
            "avg_sm_throughput_pct": (
                sum(valid_sm_throughputs) / len(valid_sm_throughputs) if valid_sm_throughputs else 0.0
            ),
            "avg_dram_throughput_pct": (
                sum(valid_dram_throughputs) / len(valid_dram_throughputs) if valid_dram_throughputs else 0.0
            ),
        }
    }

    required_results = [r for r in results if r.problem.required_speedup is not None]
    if required_results:
        metrics["performance_outcomes"] = {
            "sample_count": len(required_results),
            **{
                status: sum(r.performance_status == status for r in required_results)
                for status in ("not_measured", "invalid", "correctness_failed", "below_target", "target_met")
            },
        }

    # Add baseline comparison metrics if speedups are available
    if valid_speedups:
        metrics["baseline_comparison"] = {
            "baseline_available_count": len(valid_speedups),
            "baseline_coverage_pct": (len(valid_speedups) / len(results) * 100) if results else 0.0,
            "avg_speedup": geometric_mean(valid_speedups),
            "median_speedup": float(np.median(valid_speedups)),
            "min_speedup": float(min(valid_speedups)),
            "max_speedup": float(max(valid_speedups)),
            "regressions_count": sum(1 for s in valid_speedups if s < 1.0),
            "improvements_count": sum(1 for s in valid_speedups if s > 1.0),
            "speedup_p25": float(np.percentile(valid_speedups, 25)),
            "speedup_p75": float(np.percentile(valid_speedups, 75)),
        }

    return metrics
