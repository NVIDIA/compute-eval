# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import re
import unicodedata
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import Literal

from compute_eval.data.data_model import FileSolution, Problem, SourceFile
from compute_eval.data.loaders import load_problem_tree
from compute_eval.utils.workspace_paths import touches_hidden_tests

# v2: one prompt for every problem. The answer is a labelled fenced block per file it writes; it may leave a target
# out (the file stays as the context has it) and add source or header files. v1 asked for exactly one file.
PROMPT_FORMAT_VERSION = "compute-eval-full-file-v2"
SOLUTION_END = "<|END_SOLUTION|>"
DEFAULT_STOP_SEQUENCES = (SOLUTION_END, "\n## Example", "\n## Task")
_SUPPORTED_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hpp", ".py")
# Suffixes of the new files an answer may add.
NEW_FILE_SUFFIXES = (*_SUPPORTED_SUFFIXES, ".inc")

# A context file is left out of one-shot prompts (a one-line placeholder names it and gives its size) only when it is
# BOTH large and not text a model reads to write code. Source, headers, build files, docs and licences are never
# omitted, however long. Data, fixtures, base64 blobs and ID lists are omitted above the size limit.
OMIT_DATA_FILE_MIN_CHARS = 20_000
_READABLE_SUFFIXES = frozenset(
    {
        ".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hpp", ".hh", ".hxx", ".inc", ".inl", ".py", ".pyi",
        ".md", ".rst", ".sh", ".cmake", ".mk", ".cfg", ".toml", ".yaml", ".yml", ".ini",
    }
)  # fmt: skip
_READABLE_NAMES = ("makefile", "cmakelists.txt", "readme", "license", "licence", "notice", "copying")

_ZERO_SHOT_SYSTEM_PROMPT = (
    "You are a senior CUDA engineer. Write the complete requested source files. "
    "Preserve interfaces and return only those files."
)
_FEW_SHOT_SYSTEM_PROMPT = (
    "You are a senior CUDA engineer. Study the completed examples, then write the complete requested source "
    "files for the final task. Preserve interfaces and return only those files."
)

__all__ = [
    "CompletionPromptConfig",
    "CompletionTask",
    "FileTargets",
    "ParseReport",
    "build_completion_task",
    "load_demonstrations",
    "packaged_demonstrations_dir",
    "parse_generated_files",
    "target_files",
]


@dataclass(frozen=True)
class CompletionPromptConfig:
    """Configure a transport-neutral full-file completion prompt."""

    demonstrations: tuple[Problem, ...] = ()
    system_prompt: str | None = None
    stop_sequences: tuple[str, ...] = DEFAULT_STOP_SEQUENCES


@dataclass(frozen=True)
class CompletionTask:
    """Exact prompt and parser contract for one model completion."""

    task_id: str
    system_prompt: str
    user_prompt: str
    demonstration_task_ids: tuple[str, ...]
    stop_sequences: tuple[str, ...]
    file_targets: "FileTargets"  # what the answer may write
    prompt_format_version: str = PROMPT_FORMAT_VERSION

    @property
    def target_paths(self) -> tuple[str, ...]:
        return self.file_targets.paths

    @property
    def text_prompt(self) -> str:
        return _to_text_prompt(self.system_prompt, self.user_prompt)

    @property
    def prompt_sha256(self) -> str:
        return hashlib.sha256(self.text_prompt.encode()).hexdigest()

    def build_solution(
        self,
        completion: str,
    ) -> FileSolution:
        return self.parse_completion(completion)[0]

    def parse_completion(self, completion: str) -> "tuple[FileSolution, ParseReport]":
        """Convert a completion to a solution, plus a report of what the answer held."""
        return parse_generated_files(completion, self.task_id, self.file_targets)

    def to_manifest(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "target_paths": list(self.target_paths),
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "text_prompt": self.text_prompt,
            "prompt_sha256": self.prompt_sha256,
            "prompt_format_version": self.prompt_format_version,
            "demonstration_task_ids": list(self.demonstration_task_ids),
            "stop_sequences": list(self.stop_sequences),
        }


@cache
def _load_demonstrations(directory: Path) -> tuple[Problem, ...]:
    demonstrations = [
        problem.model_copy(update={"baseline_solution": solution}) for problem, solution in load_problem_tree(directory)
    ]
    return tuple(sorted(demonstrations, key=lambda problem: problem.task_id))


def load_demonstrations(directory: str | Path, num_shots: int) -> tuple[Problem, ...]:
    """Load a deterministic prefix of demonstrations from a directory."""
    if num_shots < 0:
        raise ValueError("num_shots must be non-negative")
    available = _load_demonstrations(Path(directory).expanduser().resolve())
    if len(available) < num_shots:
        raise ValueError(f"Requested {num_shots} demonstrations, but found {len(available)}")
    return available[:num_shots]


def packaged_demonstrations_dir() -> Path:
    """Return the installed filesystem path for the reviewed demonstrations."""
    packaged = resources.files("compute_eval.generation").joinpath("resources/few_shot_examples")
    return Path(packaged)


def build_completion_task(
    problem: Problem,
    config: CompletionPromptConfig,
) -> CompletionTask:
    """Build one full-file completion task from a problem and prompt configuration."""
    demonstrations = config.demonstrations

    for demonstration in demonstrations:
        target_files(demonstration)
    if problem.task_id in {demonstration.task_id for demonstration in demonstrations}:
        raise ValueError(f"Demonstrations overlap scored target: {problem.task_id}")

    system_prompt = config.system_prompt
    if system_prompt is None:
        system_prompt = default_system_prompt(bool(demonstrations))
    return CompletionTask(
        task_id=problem.task_id,
        system_prompt=system_prompt,
        user_prompt=_build_user_prompt(problem, demonstrations),
        demonstration_task_ids=tuple(demonstration.task_id for demonstration in demonstrations),
        stop_sequences=config.stop_sequences,
        file_targets=FileTargets.for_problem(problem),
    )


def default_system_prompt(has_demonstrations: bool) -> str:
    return _FEW_SHOT_SYSTEM_PROMPT if has_demonstrations else _ZERO_SHOT_SYSTEM_PROMPT


def target_files(problem: Problem) -> list[SourceFile]:
    """Return the files an answer is asked to write: the paths of the problem's baseline solution, in path order (the
    loader's file order depends on the file system).

    Only the paths are used. The baseline's content is never shown to the model or written into an answer: for most
    problems it is the reference solution. What the model sees of a target is its context file, if the problem has one
    at that path (a starter to edit), and otherwise only the scaffold's marker.

    Raises ValueError for a problem with no file baseline, duplicate paths, or an unsupported suffix.
    """
    solution = problem.baseline_solution
    if not isinstance(solution, FileSolution) or not solution.files:
        raise ValueError(f"Problem {problem.task_id} needs at least one solution file")
    paths = [source.path for source in solution.files]
    if len(set(paths)) != len(paths):
        raise ValueError(f"Problem {problem.task_id} has duplicate solution file paths")
    for path in paths:
        if not path.lower().endswith(_SUPPORTED_SUFFIXES):
            raise ValueError(f"Problem {problem.task_id} has an unsupported solution file: {path}")
    return sorted(solution.files, key=lambda source: source.path)


def _fence_for_path(path: str) -> str:
    suffix = path.lower()
    if suffix.endswith((".cu", ".cuh")):
        return "cuda"
    if suffix.endswith((".cc", ".cpp", ".cxx")):
        return "cpp"
    if suffix.endswith(".c"):
        return "c"
    if suffix.endswith((".h", ".hpp")):
        return "h"
    if suffix.endswith(".py"):
        return "python"
    return ""


def _comment_prefix(path: str) -> str:
    return "#" if path.lower().endswith(".py") else "//"


def is_omittable_data_file(source: SourceFile, min_chars: int = OMIT_DATA_FILE_MIN_CHARS) -> bool:
    """True for a large file that is data, not code or documentation (see OMIT_DATA_FILE_MIN_CHARS)."""
    if len(source.content) < min_chars:
        return False
    name = source.path.lower().rsplit("/", 1)[-1]
    if name.startswith(_READABLE_NAMES) or name.endswith(("-license", "-licence")):
        return False
    return not name.endswith(tuple(_READABLE_SUFFIXES))


def _format_omitted_file(source: SourceFile) -> str:
    return (
        f"--- file: {source.path}\n"
        f"[omitted from this prompt: data file, {len(source.content)} characters; it is present at this path when the "
        "solution is built and run. The Problem text and the other files describe its format.]\n"
    )


def _format_file(source: SourceFile) -> str:
    return (
        f"--- file: {source.path}\n"
        f"```{_fence_for_path(source.path)}\n"
        f"{_comment_prefix(source.path)} file: {source.path}\n"
        f"{source.content}\n"
        "```\n"
    )


def _format_problem(problem: Problem) -> str:
    sources = target_files(problem)
    target_paths = {source.path for source in sources}
    # Files are listed in path order, so the prompt is the same on every file system.
    context = "".join(
        _format_omitted_file(context_file)
        if context_file.path not in target_paths and is_omittable_data_file(context_file)
        else _format_file(context_file)
        for context_file in sorted(problem.context_files, key=lambda source: source.path)
    )
    scaffolds = "".join(_format_file(_scaffold(source)) for source in sources)
    return (
        f"Problem:\n{problem.render_prompt()}\n\n"
        f"Build command:\n{problem.build_command}\n\n"
        f"Context files:\n{context or '(none)'}\n"
        f"Solution scaffold:\n{scaffolds}"
    )


def _scaffold(source: SourceFile) -> SourceFile:
    marker = "# COMPUTE_EVAL_COMPLETION\n" if source.path.lower().endswith(".py") else "/* COMPUTE_EVAL_COMPLETION */\n"
    return SourceFile(path=source.path, content=marker)


def _build_user_prompt(target: Problem, demonstrations: Sequence[Problem]) -> str:
    examples = ""
    for index, demonstration in enumerate(demonstrations, start=1):
        completed = "".join(_format_file(source) for source in target_files(demonstration))
        examples += (
            f"\n## Example {index}\n\n"
            f"{_format_problem(demonstration)}\n"
            f"Completed solution:\n{completed}"
            f"{SOLUTION_END}\n"
        )

    first = target_files(target)[0].path
    return (
        "Write each entire target file in place of its marker. Begin the response immediately with one fenced code "
        "block per file, each containing the full completed file. Put the file's path comment, such as "
        f"`{_comment_prefix(first)} file: {first}`, on the first line inside its fence. A target file you leave out "
        "keeps its version from the context files, if it has one. You may also add a source or header file under a top-level directory "
        "that holds a target file; it is built only if the build command or an included file picks it up. After the "
        f"last closing fence, output `{SOLUTION_END}` and stop. Return no explanation, tests, or benchmark records.\n"
        f"{examples}\n"
        "## Task\n\n"
        f"{_format_problem(target)}\n"
        "Completed solution:\n"
    )


def _to_text_prompt(system_prompt: str, user_prompt: str) -> str:
    return f"{system_prompt.rstrip()}\n\n{user_prompt}" if system_prompt else user_prompt


# A fenced block of an answer, as in Markdown: a fence starts a line (up to 3 spaces of indent) and the block ends at a
# closing line of at least as many backticks and nothing else, so backticks inside a line of code, a line that starts
# with backticks and goes on, or a shorter fence inside a longer one, do not end it. A block with no closing line runs
# to the end of the answer; group "close" is then None.
_FILES_BLOCK_RE = re.compile(
    r"^ {0,3}(?P<fence>`{3,})[^\n`]*\n(?P<body>.*?)(?:^ {0,3}(?P<close>(?P=fence)`*)[ \t]*$|\Z)",
    re.DOTALL | re.MULTILINE,
)
# The label an answer puts on the first line inside each fence, as the prompt asks.
_FILE_LABEL_RE = re.compile(r"^\s*(?://|#)\s*file:\s*(?P<path>\S+)\s*$")
# Looser first-line labels that the v1 single-file parser accepted (``/* solution.cu */``, ``// solution.cu``,
# ``; file: solution.cu``). Accepted only when they name a target exactly: a comment such as ``// helpers`` is code.
_LOOSE_LABEL_RE = re.compile(
    r"^\s*(?://|#|;|/\*)\s*(?:file:\s*)?(?P<path>[A-Za-z0-9._/\-]+)\s*(?:\*/)?\s*$", re.IGNORECASE
)
# The context files' own header, ``--- file: <path>``, written as the last line before a fence whose first line has no
# label: models copy the prompt's layout.
_HEADER_LABEL_RE = re.compile(r"(?:^|\n)---\s*file:\s*(?P<path>\S+)\s*\Z")
# The label as a whole line anywhere in an answer that has no fence at all. Some models write labelled files without
# fences, even after fenced examples; such an answer is split at these lines, whatever the model.
_UNFENCED_LABEL_RE = re.compile(r"^[ \t]*(?://|#)[ \t]*file:[ \t]*(?P<path>\S+)[ \t]*$", re.MULTILINE)
# A byte-order mark a model may put before its first label.
_BOM = "﻿"
# Linux NAME_MAX, and a path length well inside PATH_MAX once the grader's workspace prefix is added.
_MAX_NAME_BYTES = 255
_MAX_NEW_PATH_BYTES = 1024


@dataclass(frozen=True)
class FileTargets:
    """What an answer may write: its target files, and new files that check_new_file() accepts.

    Holds paths only, never content: a target the answer leaves out is simply not in the solution, so the grader's
    workspace keeps whatever the context put at that path.
    """

    paths: tuple[str, ...]  # the target files, in prompt order
    new_file_dirs: frozenset[str]  # top-level directory of each target ("" for the project root)
    other_paths: frozenset[str]  # context files that are not targets, and hidden tests: never written
    test_paths: frozenset[str]

    @classmethod
    def for_problem(cls, problem: Problem) -> "FileTargets":
        paths = tuple(source.path for source in target_files(problem))
        tests = frozenset(source.path for source in problem.test_files)
        context = {source.path for source in problem.context_files} - set(paths)
        return cls(
            paths=paths,
            new_file_dirs=frozenset(_top_dir(path) for path in paths),
            other_paths=frozenset(context) | tests,
            test_paths=tests,
        )

    def check_new_file(self, path: str, written: Collection[str]) -> bool:
        """True when an answer may add ``path``, given the paths it already wrote.

        The path must be normalized and relative, have a source or header suffix, start with the top-level directory
        of a target, have no control or invisible characters, fit the file system's name limits, and not be, contain,
        or lie inside another file's path, and not touch anything a hidden test owns (the test, or its directory and
        parents), with the evaluator's own rule. Paths are also compared in lower case, so that a case-insensitive file
        system cannot reach another file either. Only the problem's logical paths are checked: nothing on the machine
        that runs generation is read. The evaluator checks the real workspace again when it grades.
        """
        logical = PurePosixPath(path)
        if logical.as_posix() != path or logical.is_absolute() or ".." in logical.parts:
            return False
        if not path.endswith(NEW_FILE_SUFFIXES):
            return False
        # No control, invisible format (zero-width, direction) or surrogate characters: a name must read as it is.
        if any(unicodedata.category(char) in ("Cc", "Cf", "Cs") for char in path):
            return False
        # A longer name cannot be created (ENAMETOOLONG) and would stop the grader while it lays out the workspace.
        if len(path.encode()) > _MAX_NEW_PATH_BYTES or any(
            len(part.encode()) > _MAX_NAME_BYTES for part in PurePosixPath(path).parts
        ):
            return False
        if _top_dir(path) not in self.new_file_dirs:
            return False
        if any(_nested(path.lower(), other.lower()) for other in (*self.paths, *self.other_paths, *written)):
            return False
        root = PurePosixPath(".")
        for name, tests in ((path, self.test_paths), (path.lower(), {test.lower() for test in self.test_paths})):
            if touches_hidden_tests(PurePosixPath(name), {PurePosixPath(test) for test in tests}, root):
                return False
        return True


def _is_text(content: str) -> bool:
    """True when content can be written as UTF-8 (no lone surrogates)."""
    try:
        content.encode()
    except UnicodeEncodeError:
        return False
    return True


def _top_dir(path: str) -> str:
    parts = PurePosixPath(path).parts
    return parts[0] if len(parts) > 1 else ""


def _nested(path: str, other: str) -> bool:
    """True when path is another file's path, or one of the two would have to be a directory holding the other."""
    return path == other or path.startswith(other + "/") or other.startswith(path + "/")


@dataclass(frozen=True)
class ParseReport:
    """What an answer held. Saved with --debug and counted in the end-of-run summary."""

    status: Literal["ok", "partial", "invalid"]  # every target written; some targets left out; no usable block
    missing_files: tuple[str, ...]  # targets the answer left out: the workspace keeps the context's file, if any
    new_files: tuple[str, ...]  # files the answer added
    duplicate_paths: tuple[str, ...]  # written by more than one complete block: the last one counts
    ignored_labels: tuple[str, ...]  # labels naming neither a target nor an allowed new file, or not valid text
    unfinished_last_block: bool  # the answer ended inside a block, usually at the output token limit
    unfenced: bool = False  # the answer had no fence; its files were split at label lines


def _block_label(lines: list[str], header: str, targets: FileTargets) -> tuple[str, bool] | None:
    """The path a block is labelled with, and whether the label is its first line (and so not part of the file).

    The first line's label comes first; a block without one takes a ``--- file:`` header written just before its fence.
    None when the block has neither.
    """
    first = lines[0].lstrip(_BOM) if lines else ""
    if label := _FILE_LABEL_RE.match(first):
        return label.group("path").removeprefix("./"), True
    if (loose := _LOOSE_LABEL_RE.match(first)) and (path := loose.group("path").removeprefix("./")) in targets.paths:
        return path, True
    if header and (outside := _HEADER_LABEL_RE.search(header.rstrip())):
        return outside.group("path").removeprefix("./"), False
    return None


def parse_generated_files(completion: str, task_id: str, targets: FileTargets) -> tuple[FileSolution, ParseReport]:
    """Parse an answer: fenced blocks, each labelled on its first line with ``// file: <path>`` or ``# file: <path>``.

    The path must equal a target (a leading ``./`` is dropped) or be a new file check_new_file() accepts; other labels
    and unlabelled blocks are ignored. A first line in the looser forms the v1 single-file parser took (``/* path */``,
    ``// path``) labels a block only when it names a target; a block with no label inside takes the path of a
    ``--- file: <path>`` line just before its fence. When a path appears twice, the last complete block counts; an
    unfinished last block (the output stopped inside it) never replaces a complete block. With exactly one target, an
    answer that is one unlabelled block is that target. An answer with no fence at all is split at whole-line labels
    that name a target or an allowed new file; other text, and anything before the first such label, is not a file.

    The solution holds only the files the answer wrote, targets first in path order and then new files. A target the
    answer leaves out is not in it, so grading keeps the context's version of that file (or no file, when the context
    has none). An answer with no usable block gives an empty solution, which grades as a failure.
    """
    text = completion.replace("\r\n", "\n").replace("\r", "\n")
    blocks = list(_FILES_BLOCK_RE.finditer(text))
    unfinished = bool(blocks) and blocks[-1].group("close") is None
    target_set = set(targets.paths)
    # (body, the text between the previous block and this one)
    bodies = [
        (block.group("body"), text[blocks[i - 1].end() if i else 0 : block.start()]) for i, block in enumerate(blocks)
    ]
    if not blocks:
        text = text.split(SOLUTION_END, 1)[0]
        starts = [
            label.start()
            for label in _UNFENCED_LABEL_RE.finditer(text)
            if (path := label.group("path").removeprefix("./")) in target_set or targets.check_new_file(path, ())
        ]
        bodies = [(text[start:end], "") for start, end in pairwise([*starts, len(text)])]
    written: dict[str, str] = {}
    duplicates: list[str] = []
    ignored: list[str] = []
    labels = 0
    for index, (body, header) in enumerate(bodies):
        lines = body.lstrip("\n").split("\n")
        labelled = _block_label(lines, header, targets)
        if labelled is None:
            continue
        path, inside = labelled
        labels += 1
        if path not in target_set and path not in written and not targets.check_new_file(path, written):
            ignored.append(path)
            continue
        # A label inside the fence is not part of the file; with a header outside it, the whole body is the file.
        content = "\n".join(lines[1:]) if inside else body
        if not _is_text(content):  # e.g. a lone surrogate: the grader could not write it; never repaired
            ignored.append(path)
            continue
        if path in written:
            if unfinished and index == len(bodies) - 1:
                continue
            duplicates.append(path)
        written[path] = content
    if len(targets.paths) == 1 and len(blocks) == 1 and not labels and _is_text(blocks[0].group("body")):
        written[targets.paths[0]] = blocks[0].group("body")

    missing = tuple(path for path in targets.paths if path not in written)
    files = [SourceFile(path=path, content=written[path]) for path in targets.paths if path in written]
    files += [SourceFile(path=path, content=content) for path, content in written.items() if path not in target_set]
    report = ParseReport(
        status="invalid" if not written else "partial" if missing else "ok",
        missing_files=missing,
        new_files=tuple(path for path in written if path not in target_set),
        duplicate_paths=tuple(duplicates),
        ignored_labels=tuple(ignored),
        unfinished_last_block=unfinished,
        unfenced=not blocks and bool(bodies),
    )
    return FileSolution(task_id=task_id, files=files), report
