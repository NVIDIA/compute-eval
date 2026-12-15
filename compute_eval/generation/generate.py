# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import dataclasses
import json
import locale
import os
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from random import Random
from typing import Annotated, Literal, NamedTuple, Self
from urllib.parse import urlparse

import tqdm
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from compute_eval.data.data_model import FileSolution, PatchSolution, Problem, ReleaseVersion, ValidGroup
from compute_eval.data.data_pack import ProblemDatapack, SolutionDatapack, open_problem_datapack
from compute_eval.data.utils import read_solutions
from compute_eval.generation.prompting import (
    DEFAULT_STOP_SEQUENCES,
    CompletionPromptConfig,
    ParseReport,
    build_completion_task,
    load_demonstrations,
    target_files,
)

from . import ModelInterface, get_model_class
from .model import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_REQUEST_TIMEOUT,
    ContextLengthExceeded,
    ProviderRequestError,
    redact_secrets,
)

# Longest one-shot prompt (system + user text, in characters) sent to a model by default: about 100 K tokens.
DEFAULT_MAX_PROMPT_CHARS = 400_000
# HTTP statuses that mean the credentials are wrong for every request: they stop the run even with
# on_provider_error=record.
CREDENTIAL_STATUS_CODES = frozenset({401, 403})
# With on_provider_error=record, stop the run when this many requests failed for good before any request got a reply
# (an answer, or a rejection of the prompt as too long): a wrong endpoint, a bad setting or a dead service would
# otherwise be paid for on every problem. Only the requests of the current run count, also after a resume.
ABORT_AFTER_FAILURES_WITHOUT_ANSWER = 5

_SOLUTION_ADAPTER = TypeAdapter(Annotated[FileSolution | PatchSolution, Field(discriminator="type")])


class CompletionConfig(BaseModel):
    """Configure a completion run."""

    model_config = ConfigDict(extra="forbid")

    release: ReleaseVersion | None = Field(
        default=None,
        description="Release to generate for, such as 2026-2. Omit for the current release.",
    )
    hf_revision: str | None = Field(
        default=None,
        description="Power users: pin the HuggingFace dataset to this commit hash, branch, or tag for "
        "bit-exact reproducibility. Combine with release to load that release as of this revision.",
    )
    include: list[ValidGroup] | None = Field(
        default=None,
        description="Run only these groups, instead of the release's default selection.",
    )
    exclude: list[ValidGroup] | None = Field(
        default=None,
        description="Leave these groups out of the release's default selection (or of every problem with all_groups).",
    )
    all_groups: bool = Field(
        default=False,
        description="Run every problem in the release, instead of its default selection.",
    )
    problems_datapack_dir: str | None = Field(
        default=None,
        description="Internal: a directory of '{release}-problems.tar.gz' archives to load a named release from "
        "instead of HuggingFace, when the archive exists.",
    )
    problems_source: str | None = Field(
        default=None,
        description=(
            "Where to load problems from. None loads from HuggingFace (nvidia/compute-eval), "
            "unless problems_datapack_dir holds the named release. A .tar.gz path opens that "
            "problems archive directly; any other path is treated as a directory of YAML problem specs."
        ),
    )
    demonstrations_dir: str | None = None
    solutions_per_problem: int = Field(default=1, gt=0)
    n_workers: int = Field(default=10, gt=0)
    system_prompt: str | None = None
    model: str = Field(description="Model to use for generation")
    base_url: str | None = None
    reasoning: str | None = None
    thinking: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    temp_dir: str | None = None
    output_dir: str | None = None
    api_mode: Literal["chat", "completion"] = "chat"
    debug: bool = False
    num_shots: int = Field(default=0, ge=0)
    seed: int = 0
    limit: int | None = Field(default=None, gt=0)
    stop: list[str] | None = Field(
        default=None,
        description="Stop strings sent with each request. Omit for the built-in ones (the end-of-solution marker and the "
        "start of the next prompt section). An empty list sends no stop field, for providers that reject it; the answer "
        "is then cut where the first of the built-in stop strings appears, before it is parsed.",
    )
    request_timeout: float = Field(
        default=DEFAULT_REQUEST_TIMEOUT,
        gt=0,
        description="Seconds to wait for a response (with stream, for each chunk) before the request fails with a timeout.",
    )
    stream: bool = Field(
        default=False,
        description="Read the response as a stream and assemble it, so that a long answer does not meet a gateway's idle "
        "timeout. Token usage is asked for with stream_options; if the provider rejects the request with HTTP 400 or 422 "
        "and its error names stream_options, the request is sent again without that field and reports no usage.",
    )
    max_retries: int = Field(
        default=DEFAULT_MAX_RETRIES,
        ge=0,
        description="Backoff retries for a request that fails with HTTP 429, 500, 502, 503 or 504.",
    )
    client_max_retries: int | None = Field(
        default=None,
        ge=0,
        description="Retries made by the OpenAI client library itself (timeouts, connection errors, 429, 5xx) before "
        "max_retries counts a failure. Omit for the library default (2). A request that times out before the answer "
        "starts is tried 1 + this many times (a stream that stalls part way is not retried), so with a long "
        "request_timeout set it to 0.",
    )
    record_metadata: bool = Field(
        default=False,
        description="Store generation_info with every answer in the solutions datapack: the model, the endpoint host, "
        "the request settings, the finish reason, token usage as the provider returned it, retries and timing. Off by "
        "default, so a default datapack is unchanged. Also on with on_provider_error=record.",
    )
    on_provider_error: Literal["abort", "record"] = Field(
        default="abort",
        description="What to do when a request fails for good (timeout, connection error, retries used up, an HTTP "
        "error other than a context-window error, a response body that is not valid JSON or not UTF-8 or that holds no "
        "answer, a broken or incomplete stream). 'abort' stops the run with the error, as before. 'record' goes on: "
        "the sample is an empty solution with failure_reason 'provider_error: <label>: <message>', which evaluation "
        "grades as a failed sample; it is not kept in temp_dir, so running the same command again asks only for those "
        "samples. Even then, the run stops on a 401 or 403, on 5 failures before any request gets a reply (a rejection "
        "of a too-long prompt counts as a reply), on a max_tokens too large for the context window, and on a "
        "context-window error that does not say whether the prompt or the output is too long. A run that sent fewer "
        "than 5 requests and got no reply to any writes its datapack and then ends with an error; with 5 or more, the "
        "5-failure stop comes first and writes no datapack. The 5-failure stop and this rule count only the requests "
        "of the current run, also after a resume.",
    )
    max_prompt_chars: int = Field(
        default=DEFAULT_MAX_PROMPT_CHARS,
        ge=0,
        description="A prompt (system + user text) longer than this many characters is not sent; the sample is "
        "recorded as a failure with the reason prompt_too_large. 0 disables the limit.",
    )

    @field_validator("include", "exclude", mode="before")
    @classmethod
    def coerce_to_list(cls, value):
        if value is None or isinstance(value, list):
            return value
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        raise ValueError(f"Expected a comma-separated string or list, got {type(value).__name__}")

    @model_validator(mode="after")
    def validate_options(self) -> Self:
        if self.include is not None and self.exclude is not None:
            raise ValueError("include and exclude are mutually exclusive")
        if self.reasoning is not None and self.thinking:
            raise ValueError("reasoning and thinking are mutually exclusive")
        if self.api_mode == "completion" and (self.reasoning is not None or self.thinking):
            raise ValueError("Raw completion mode does not support reasoning or thinking")
        if self.num_shots and self.demonstrations_dir is None:
            raise ValueError("demonstrations_dir is required when num_shots is positive")
        return self


class _Answer(NamedTuple):
    solution: FileSolution
    report: ParseReport | None  # None when no answer was parsed (the prompt was not sent, or the request failed)
    output_limit: bool  # the model stopped at its output token limit
    provider_error: str | None = None  # the label of a request that failed for good (on_provider_error=record)


def _complete_problem(
    problem: Problem,
    config: CompletionConfig,
    prompt_config: CompletionPromptConfig,
    request_options: dict,
) -> _Answer:
    model_class = get_model_class(config.model)
    model_instance: ModelInterface = model_class(model_name=config.model, base_url=config.base_url)
    task = build_completion_task(problem, prompt_config)
    request_prompt = task.text_prompt if config.api_mode == "completion" else task.user_prompt
    completion, failure, provider_failure = "", None, None
    started_at, clock = datetime.now(UTC), time.monotonic()
    # A prompt the model cannot take is a failed sample of that problem, with the reason kept. Any other request error
    # stops the run as before, unless on_provider_error=record records it as a provider error.
    if config.max_prompt_chars and len(task.text_prompt) > config.max_prompt_chars:
        failure = f"prompt_too_large: {len(task.text_prompt)} characters > --max_prompt_chars {config.max_prompt_chars}"
    else:
        try:
            if config.api_mode == "completion":
                completion = model_instance.generate_text_completion(request_prompt, request_options)
            else:
                completion = model_instance.generate_response(task.system_prompt, task.user_prompt, request_options)
        except ContextLengthExceeded as error:
            # The built-in model classes remove the key before they cut the provider's text; this also covers others.
            failure = f"context_length_exceeded: {redact_secrets(error.detail, _run_key(model_instance))}"
        except ProviderRequestError as error:
            # An infrastructure failure, not an answer of the model. Recorded only when asked, and never for bad
            # credentials, which would fail every request.
            if config.on_provider_error != "record" or error.status_code in CREDENTIAL_STATUS_CODES:
                raise
            provider_failure = error
            failure = f"provider_error: {error.error_type}: {_provider_error_message(error, model_instance)}"
    elapsed = time.monotonic() - clock
    # A reasoning model can spend its whole output budget thinking and return no text at all (None).
    completion = completion or ""
    finish_reason = getattr(model_instance, "last_finish_reason", None)
    output_limit = finish_reason == "length"
    # With no stop strings sent (an empty stop list), the model may write on after the end marker or into the next prompt
    # section: cut the answer where the first built-in stop string appears, as a provider would. When stop strings are
    # sent, the answer is parsed whole, as before.
    answer = completion if request_options.get("stop") else _cut_at_first_stop(completion)

    solution, report = (FileSolution(task_id=task.task_id), None) if failure else task.parse_completion(answer)
    extra: dict[str, object] = {"failure_reason": failure} if failure else {}
    # Recorded with or without --debug: a sample cut off by the output token limit, and why an empty one failed.
    if output_limit:
        extra["output_token_limit"] = True
        if not solution.files and not failure:
            extra["failure_reason"] = (
                "output_token_limit: the model stopped at its output token limit with no usable code"
            )
    # Also recorded with or without --debug: an answer that ends inside a block although the provider reported
    # a finish other than the output limit (such as "stop"). A record only: files and grading are unchanged.
    if report is not None and report.unfinished_last_block and finish_reason is not None and not output_limit:
        extra["truncated_without_length_signal"] = True
    if config.record_metadata or config.on_provider_error == "record":
        status = failure.split(":", 1)[0] if failure else "ok"
        extra["generation_info"] = info = _generation_info(
            config, model_instance, request_options, status=status, started_at=started_at, elapsed=elapsed
        )
        if provider_failure is not None:
            info |= {"error_type": provider_failure.error_type, "status_code": provider_failure.status_code}
    if config.debug:
        parse_info = dataclasses.asdict(report) if report else {}
        extra |= {
            "system_prompt": task.system_prompt,
            "prompt": request_prompt,
            "generated_completion": completion,
            "demonstration_task_ids": list(task.demonstration_task_ids),
            **({"parse_info": parse_info} if parse_info else {}),
        }
    if extra:
        solution = FileSolution(task_id=solution.task_id, files=solution.files, **extra)
    return _Answer(solution, report, output_limit, provider_failure.error_type if provider_failure else None)


def _cut_at_first_stop(completion: str) -> str:
    """The text before the first of the built-in stop strings, or all of it when none appears."""
    found = [index for stop in DEFAULT_STOP_SEQUENCES if (index := completion.find(stop)) >= 0]
    return completion[: min(found)] if found else completion


def _run_key(model_instance: ModelInterface) -> str | None:
    """The run's API key, or None when it cannot be read."""
    with contextlib.suppress(Exception):
        return model_instance.api_key
    return None


def _provider_error_message(error: ProviderRequestError, model_instance: ModelInterface) -> str:
    """The error, its HTTP status and what the provider said, on one line, with credentials removed before the cut."""
    text = str(error)
    if error.status_code is not None:
        text += f" (HTTP {error.status_code})"
    if error.detail:
        text += f"; provider said: {error.detail}"
    return redact_secrets(" ".join(text.split()), _run_key(model_instance))[:500]


def _generation_info(
    config: CompletionConfig,
    model_instance: ModelInterface,
    request_options: dict,
    *,
    status: str,
    started_at: datetime,
    elapsed: float,
) -> dict[str, object]:
    """How one answer was produced: model, endpoint host, the request settings, how it ended, usage and timing.

    ``status`` is "ok" when an answer came back, otherwise the first word of failure_reason. Never holds a key or the
    full URL; ``usage`` is the provider's own usage object, unchanged.
    """
    base_url = getattr(model_instance, "base_url", None) or config.base_url
    sent: dict[str, object] = {"api_mode": config.api_mode}
    for name in ("max_tokens", "temperature", "top_p", "reasoning"):
        if request_options.get(name) is not None:
            sent[name] = request_options[name]
    if request_options.get("thinking"):
        sent["thinking"] = True
    # stream, timeout and retries, as this model used them
    used = getattr(model_instance, "request_settings", None)
    sent |= (
        used(request_options) if callable(used) else ModelInterface.request_settings(model_instance, request_options)
    )
    sent["stop_sent"] = bool(request_options.get("stop"))
    return {
        "status": status,
        "model": getattr(model_instance, "model_name", None) or config.model,
        "base_url_host": urlparse(base_url).hostname if base_url else None,
        "request": sent,
        "finish_reason": getattr(model_instance, "last_finish_reason", None),
        "usage": getattr(model_instance, "last_usage", None),
        "retries": getattr(model_instance, "last_retries", 0),
        "elapsed_seconds": round(elapsed, 3),
        "started_at": started_at.isoformat(timespec="milliseconds"),
        "ended_at": datetime.now(UTC).isoformat(timespec="milliseconds"),
    }


def _resolve_problems_source(config: CompletionConfig) -> str | None:
    """Pick the problems source for open_problem_datapack.

    An explicit ``problems_source`` wins. Otherwise, when ``problems_datapack_dir``
    is set and a release is named, use the conventional ``{release}-problems.tar.gz``
    there if it exists. In every other case return None, so problems load from
    HuggingFace, the source of truth.
    """
    if config.problems_source is not None:
        return config.problems_source
    if config.problems_datapack_dir is None or config.release is None or config.hf_revision is not None:
        return None
    conventional = Path(config.problems_datapack_dir) / f"{config.release}-problems.tar.gz"
    return str(conventional) if conventional.exists() else None


def generate_samples(config: CompletionConfig) -> tuple[Path, Path]:
    source = _resolve_problems_source(config)
    with open_problem_datapack(
        config.release,
        source,
        hf_revision=config.hf_revision,
        include=config.include,
        exclude=config.exclude,
        all_groups=config.all_groups,
    ) as datapack:
        release = datapack.metadata.release
        if config.release is not None and release != config.release:
            raise ValueError(f"Problems datapack release {release} does not match expected release {config.release}")
        problems: list[Problem] = list(datapack.read_items())
        selection = datapack.selection
    if not problems:
        raise ValueError(f"No problems selected ({selection.describe()}); check the group names and the release.")
    print(f"Generating for {selection.summary(release, len(problems))}")
    if selection.kind == "default" and selection.groups is not None:
        print("  Pass --all_groups to run every problem in the release, or --include to choose groups.")
    # The groups actually loaded, sorted for a deterministic solutions manifest;
    # evaluation loads exactly these groups.
    groups = sorted({problem.group for problem in problems})

    demonstrations = (
        load_demonstrations(config.demonstrations_dir, config.num_shots)
        if config.demonstrations_dir is not None
        else ()
    )
    prompt_config = CompletionPromptConfig(
        demonstrations=demonstrations,
        system_prompt=config.system_prompt,
        stop_sequences=tuple(config.stop) if config.stop is not None else DEFAULT_STOP_SEQUENCES,
    )
    targets = _select_targets(
        problems,
        list(demonstrations),
        seed=config.seed,
        limit=config.limit,
    )
    print(f"Using demonstration tasks: {[problem.task_id for problem in demonstrations]}")
    safe_model = config.model.replace("/", "-")
    temp_path = Path(config.temp_dir or f"{safe_model}-{config.num_shots}shot-temp")
    temp_path.mkdir(parents=True, exist_ok=True)
    result_paths = {problem.task_id: _result_path(temp_path, problem.task_id) for problem in targets}
    task_counts = {task_id: _count_saved_answers(path) for task_id, path in result_paths.items()}
    resumed = sum(task_counts.values())
    if resumed:
        print(f"Resuming from {temp_path}: {resumed} finished answer(s) found; only the missing ones are requested.")
    request_options = {
        "reasoning": config.reasoning,
        "thinking": config.thinking,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "max_tokens": config.max_tokens,
        "stop": list(prompt_config.stop_sequences),
        # How the request is made: stream goes into the request; the other three are client settings, never sent.
        "stream": config.stream,
        "request_timeout": config.request_timeout,
        "max_retries": config.max_retries,
        "client_max_retries": config.client_max_retries,
    }

    futures: dict[Future, str] = {}
    summary = _RunSummary()
    provider_errors: dict[str, list[FileSolution]] = {}
    save_lock = threading.Lock()
    stop_requests = threading.Event()  # set when a request fails for good: samples not yet started then do nothing
    first_error: Exception | None = None
    with ThreadPoolExecutor(max_workers=config.n_workers) as executor:
        for problem in targets:
            remaining = config.solutions_per_problem - task_counts[problem.task_id]
            for _ in range(max(remaining, 0)):
                future = executor.submit(
                    _complete_and_save,
                    result_paths[problem.task_id],
                    save_lock,
                    stop_requests,
                    problem,
                    config,
                    prompt_config,
                    request_options,
                )
                futures[future] = problem.task_id

        try:
            for future in tqdm.tqdm(as_completed(futures), total=len(futures), desc="Generating solutions"):
                if future.cancelled():
                    continue
                try:
                    answer = future.result()
                except Exception as error:
                    # Stop asking for more, but let the requests already running finish: each saves its own answer as
                    # soon as it is back, so nothing that was paid for is lost. The first error is raised below.
                    if first_error is None:
                        first_error = error
                        _cancel(futures)
                    else:
                        tqdm.tqdm.write(f"WARNING: another request failed for {futures[future]}: {error}")
                    continue
                if answer is None:  # not started: an earlier request failed for good
                    continue
                summary.add(answer)
                if answer.provider_error is None:
                    continue
                # Not a finished answer: it goes into the datapack as a failed sample but never into temp_dir, so
                # running the same command again asks for it.
                provider_errors.setdefault(answer.solution.task_id, []).append(answer.solution)
                tqdm.tqdm.write(f"WARNING: {answer.solution.task_id}: {answer.solution.failure_reason}")
                failed = summary.provider_errors.total()  # this run's requests only, also after a resume
                if first_error is None and not summary.answered and failed >= ABORT_AFTER_FAILURES_WITHOUT_ANSWER:
                    first_error = ProviderRequestError(
                        f"The first {failed} requests all failed for good and none got an answer "
                        f"({summary.provider_error_counts()}); last: {answer.solution.failure_reason}. Stopping "
                        "instead of paying for the rest.",
                        "all_requests_failed",
                    )
                    stop_requests.set()
                    _cancel(futures)
        except BaseException:
            # Ctrl-C, or an error in this thread: start no queued request; the running ones save their answers.
            _cancel(futures)
            if running := sum(1 for other in futures if other.running()):
                print(
                    f"\nStopping: waiting for {running} running request(s) so that their answers are saved (up to "
                    f"the request timeout, {config.request_timeout:g} s per try). Press Ctrl-C again to quit at once "
                    "and lose them.",
                    flush=True,
                )
                # Wait here, not in the executor's exit: a Ctrl-C there stops the wait for one thread only, and
                # the process still waits for the others.
                try:
                    executor.shutdown(wait=True)
                except KeyboardInterrupt:
                    still_running = sum(1 for other in futures if other.running())
                    print(
                        f"\nQuitting now: the {still_running} request(s) still running are not saved; every "
                        f"finished answer is in {temp_path}.",
                        flush=True,
                    )
                    os._exit(130)
            raise

    if first_error is not None:
        try:
            saved = f"{sum(_count_saved_answers(path) for path in result_paths.values())} finished answer(s) are saved"
        except _UnreadableSavedAnswer as error:  # say so, but raise the error that stopped the run
            print(f"WARNING: {error}")
            saved = "The finished answers are kept"
        detail = getattr(first_error, "detail", None)
        print(
            "Run stopped by an error"
            + (f" (provider said: {detail})" if detail else "")
            + f". {saved} in {temp_path}; run the same command again with the same --temp_dir to ask only for the rest."
        )
        raise first_error

    all_results = [
        solution
        for task_id, path in result_paths.items()
        for solution in [*(read_solutions(path) if path.exists() else ()), *provider_errors.get(task_id, ())]
    ]
    expected = len(targets) * config.solutions_per_problem
    if len(all_results) != expected:
        raise ValueError(f"Sample generation incomplete: expected {expected}, found {len(all_results)}")

    output_path = Path(config.output_dir or ".")
    output_path.mkdir(parents=True, exist_ok=True)
    run_name = f"{release}{selection.name_suffix}"
    solutions_file = output_path / f"{run_name}-{safe_model}-{config.num_shots}shot-solutions.tar.gz"
    problems_file = output_path / f"{run_name}-seed{config.seed}-n{len(targets)}-problems.tar.gz"
    SolutionDatapack.create(solutions_file, all_results, release, groups=groups, selection=selection.to_metadata())
    ProblemDatapack.create(
        problems_file,
        targets,
        release,
        description="Scored target subset for full-solution generation",
    )

    if provider_errors:
        # Keep the finished answers: running the same command again asks only for the failed samples.
        print(f"Kept the finished answers in {temp_path}, so that running again asks only for the failed samples.")
    else:
        for path in result_paths.values():
            path.unlink(missing_ok=True)
        try:
            temp_path.rmdir()
        except OSError:
            print(f"Kept non-empty temporary directory: {temp_path}")

    print(f"Wrote solutions to {solutions_file}")
    print(f"Wrote scored problem subset to {problems_file}")
    summary.print(all_results, temp_path)
    if provider_errors and not summary.answered:  # every request this run sent failed, also after a resume
        if resumed:
            message = (
                f"Every request this run sent failed ({summary.provider_error_counts()}). The solutions datapack "
                f"{solutions_file} holds the {resumed} answer(s) reused from {temp_path} and failed samples for the "
                "rest: do not grade it until they are filled in."
            )
        else:
            message = (
                f"Every request failed ({summary.provider_error_counts()}). The solutions datapack {solutions_file} "
                "holds only failed samples and says nothing about the model: do not grade it."
            )
        raise ProviderRequestError(message, "all_requests_failed")
    return solutions_file, problems_file


def _select_targets(
    problems: list[Problem],
    demonstrations: list[Problem],
    seed: int,
    limit: int | None,
) -> list[Problem]:
    for problem in [*problems, *demonstrations]:
        target_files(problem)

    targets = sorted(problems, key=lambda problem: problem.task_id)
    Random(seed).shuffle(targets)

    overlapping_ids = {problem.task_id for problem in targets} & {problem.task_id for problem in demonstrations}
    if overlapping_ids:
        raise ValueError(f"Demonstrations overlap scored targets: {sorted(overlapping_ids)}")
    return targets[:limit]


class _RunSummary:
    """The end-of-run summary. Parse, output-limit and provider-error counts cover the answers requested in this run."""

    def __init__(self) -> None:
        self.files: Counter[str] = Counter()
        self.limit_problems: Counter[str] = Counter()
        self.limit_without_code = 0
        self.cut_without_length_signal: Counter[str] = Counter()
        self.provider_errors: Counter[str] = Counter()  # by label
        self.provider_error_problems: Counter[str] = Counter()
        # Requests the provider answered, including a rejection of the prompt as too long; a prompt never sent does
        # not count.
        self.answered = 0

    def provider_error_counts(self) -> str:
        return ", ".join(f"{count} {label}" for label, count in sorted(self.provider_errors.items()))

    def add(self, answer: _Answer) -> None:
        reason = (answer.solution.model_extra or {}).get("failure_reason") or ""
        if answer.provider_error is not None:
            self.provider_errors[answer.provider_error] += 1
            self.provider_error_problems[answer.solution.task_id] += 1
        elif not reason.startswith("prompt_too_large"):
            self.answered += 1
        report = answer.report
        if report is not None:
            self.files["answers"] += 1
            self.files[report.status] += 1
            self.files["unfinished"] += report.unfinished_last_block
            self.files["with_new_files"] += bool(report.new_files)
            self.files["ignored_labels"] += len(report.ignored_labels)
        if answer.output_limit:
            self.limit_problems[answer.solution.task_id] += 1
            self.limit_without_code += not answer.solution.files
        if (answer.solution.model_extra or {}).get("truncated_without_length_signal"):
            self.cut_without_length_signal[answer.solution.task_id] += 1

    def print(self, solutions: list[FileSolution], temp_path: Path) -> None:
        reasons = [(solution.model_extra or {}).get("failure_reason") for solution in solutions]
        failures = Counter(
            reason.split(":", 1)[0]
            for reason in reasons
            if reason and reason.startswith(("prompt_too_large", "context_length_exceeded"))
        )
        if failures:
            counts = ", ".join(f"{count} {reason}" for reason, count in sorted(failures.items()))
            print(
                f"PROMPT TOO LONG: {failures.total()} of {len(solutions)} sample(s) got no answer because the prompt "
                f"did not fit ({counts}). They count as failed samples; each records its failure_reason. Raise "
                "--max_prompt_chars (0 disables it) or use a model with a longer context."
            )
        if self.files["answers"]:
            files = self.files
            print(
                f"Answers this run: {files['answers']} parsed, {files['ok']} complete, {files['partial']} partial "
                f"(target files left out stay as in the context), {files['invalid']} with no usable block (graded "
                f"as failures), {files['unfinished']} ending inside a block, {files['with_new_files']} adding new "
                f"files, {files['ignored_labels']} label(s) ignored (see parse_info with --debug)."
            )
        if self.limit_problems:
            problems = sorted(self.limit_problems)
            print(
                f"OUTPUT TOKEN LIMIT: {sum(self.limit_problems.values())} answer(s) for {len(problems)} problem(s) "
                f"stopped at the output token limit; {self.limit_without_code} of them held no usable code and are "
                "graded as model failures. A reasoning model can use the whole budget before it writes any code: "
                "raise --max_tokens or lower --reasoning."
            )
            print(f"  Problems: {', '.join(problems[:10])}" + (" ..." if len(problems) > 10 else ""))
        if self.cut_without_length_signal:
            problems = sorted(self.cut_without_length_signal)
            print(
                f"CUT OFF WITHOUT A LENGTH SIGNAL: {self.cut_without_length_signal.total()} answer(s) for "
                f"{len(problems)} problem(s) end inside a block, but the provider reported a finish other than the "
                "output token limit. They are graded as written and record truncated_without_length_signal."
            )
            print(f"  Problems: {', '.join(problems[:10])}" + (" ..." if len(problems) > 10 else ""))
        if self.provider_errors:
            problems = sorted(self.provider_error_problems)
            print(
                f"PROVIDER ERRORS: {self.provider_errors.total()} sample(s) for {len(problems)} problem(s) got no "
                f"answer because the request failed for good ({self.provider_error_counts()}). These are "
                "infrastructure failures, not answers of the model: each is an empty solution whose failure_reason "
                "starts with provider_error, and evaluation grades it as a failed sample, so pass@k is a lower bound "
                f"until they are filled in. Run the same command again with --temp_dir {temp_path} to ask only for "
                "these samples; the finished answers are reused."
            )
            print(f"  Problems: {', '.join(problems[:10])}" + (" ..." if len(problems) > 10 else ""))


def _result_path(directory: Path, task_id: str) -> Path:
    return directory / f"{task_id.replace('/', '_')}.jsonl"


def _cancel(futures: dict[Future, str]) -> None:
    for future in futures:
        future.cancel()


def _complete_and_save(
    result_path: Path,
    lock: threading.Lock,
    stop_requests: threading.Event,
    problem: Problem,
    config: CompletionConfig,
    prompt_config: CompletionPromptConfig,
    request_options: dict,
) -> _Answer | None:
    """Get one answer and append it to temp_dir at once, from the worker thread.

    Saving here, not in the thread that collects results, puts an answer on disk the moment it is back, even if the
    run is interrupted or another request fails. A provider_error sample is returned but not saved: it is not a
    finished answer, and running again must ask for it.
    """
    if stop_requests.is_set():
        return None  # an earlier request failed for good: do not start this one
    try:
        answer = _complete_problem(problem, config, prompt_config, request_options)
    except Exception:
        stop_requests.set()
        raise
    if answer.provider_error is None:
        with lock:
            _append_result(result_path, answer.solution)
    return answer


def _append_result(path: Path, solution: FileSolution) -> None:
    """Append one JSON line, as write_solutions does, and flush it to disk."""
    with path.open("a") as result_file:
        result_file.write(solution.model_dump_json(serialize_as_any=True) + "\n")
        result_file.flush()
        os.fsync(result_file.fileno())


class _UnreadableSavedAnswer(ValueError):
    """A complete line of a temp result file that does not read back as a saved answer."""


def _count_saved_answers(path: Path) -> int:
    """Count the finished answers in a temp result file, first repairing damage from an interrupted write.

    Each answer is appended as one line, with its newline, in one write. A run killed in the middle of that write can
    only leave a last line with no newline at its end, cut short, even inside a multi-byte character. That line, and
    only that line, is dropped when it does not read back as a saved answer (the file is replaced in one step), so a
    re-run asks for that sample again. Lines are decoded in the encoding the file is written and read in
    (_append_result and read_solutions open it in text mode, so the locale's encoding, UTF-8 on most systems). A
    complete line that does not decode or parse may be a finished answer written under other locale or UTF-8 mode
    settings: it raises _UnreadableSavedAnswer and the file is left as it is. Blank lines are skipped.
    """
    if not path.exists():
        return 0
    encoding = locale.getpreferredencoding(False)  # what open() uses when no encoding is given
    data = path.read_bytes()
    *complete, last = data.split(b"\n")  # not splitlines(): JSON keeps U+2028 and U+0085 unescaped inside strings
    count = 0
    for number, line in enumerate(complete, 1):
        if not line.strip():  # a blank line
            continue
        if problem := _saved_line_problem(line, encoding):
            raise _UnreadableSavedAnswer(
                f"Cannot resume from {path}: line {number} is complete but {problem}. It may be a finished answer "
                "written under other locale or UTF-8 mode settings, so the file is left as it is and nothing was "
                "requested. Resume with the same locale and UTF-8 mode settings (such as LC_ALL, LANG and PYTHONUTF8) "
                "as the run that wrote it, or use a new --temp_dir."
            )
        count += 1
    if not last.strip():  # the file ends with a newline (or only blanks follow it): nothing was cut short
        return count
    if problem := _saved_line_problem(last, encoding):
        repaired_data = data[: len(data) - len(last)]
        print(
            f"WARNING: dropped the last line of {path}: it has no newline at its end (a write cut short) and "
            f"{problem}. That sample will be requested again."
        )
    else:  # a whole answer that lost only its newline: keep it
        repaired_data, count = data + b"\n", count + 1
    repaired = path.with_name(path.name + ".repair")
    repaired.write_bytes(repaired_data)
    os.replace(repaired, path)
    return count


def _saved_line_problem(line: bytes, encoding: str) -> str | None:
    """Why a line of a temp result file is not a saved answer, or None when it is one."""
    try:
        text = line.decode(encoding)
    except UnicodeDecodeError:
        return f"does not decode as {encoding}"
    try:
        _SOLUTION_ADAPTER.validate_python(json.loads(text, strict=False))
    except ValueError:  # JSON and pydantic validation errors are both ValueError
        return "is not a saved answer"
    return None
