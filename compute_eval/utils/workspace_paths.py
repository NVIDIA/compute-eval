# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Workspace path rules shared by the evaluator and the one-shot answer parser (pure functions, no heavy imports)."""

from collections.abc import Collection
from pathlib import Path, PurePath


def resolve_workspace_path(work_dir: Path, file_path: str) -> Path:
    if Path(file_path).is_absolute():
        raise ValueError(f"Absolute file paths are not allowed: {file_path}")
    if ".." in Path(file_path).parts:
        raise ValueError(f"Parent directory segments are not allowed: {file_path}")

    workspace_root = work_dir.resolve()
    target_path = (workspace_root / file_path).resolve(strict=False)
    target_path.relative_to(workspace_root)
    return target_path


def touches_hidden_tests(path: PurePath, test_paths: Collection[PurePath], root: PurePath) -> bool:
    """True when a solution path may not be written: it is a hidden test, or lies under or above a test's directory.

    A hidden test owns its directory, including helper files supplied by a solution. A test at workspace root protects
    only itself, not all public source files. All paths must be made the same way: the evaluator passes real
    paths from resolve_workspace_path, the one-shot parser passes the problem's logical paths with root "."
    """
    if path in test_paths:
        return True
    test_dirs = {test.parent for test in test_paths if test.parent != root}
    return any(path == directory or directory in path.parents or path in directory.parents for directory in test_dirs)
