# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which problems of a release a run loads.

A release holds every problem in it, but it can declare a smaller *default selection*:
the problems a run loads when it names no groups. The declaration lives in the dataset,
in the release's ``metadata.json``, so it can change from one release to the next
without a harness update::

    "default_selection": {"version": 1, "groups": ["cutlass", "cute-dsl", ...]}

A release without one selects every problem, which is what every release before
2026.3 means.

The format is versioned. A harness that meets a declaration it does not understand
never applies part of it: depending on the caller it either loads every problem and
says so, or stops before doing any work (see ``resolve_selection``). Either way, no run
is reported as a release's default when it was not.
"""

import hashlib
import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from compute_eval.data.data_model import validate_group_name

LOGGER = logging.getLogger(__name__)

#: The only declaration version this harness understands.
DEFAULT_SELECTION_VERSION = 1

SelectionKind = Literal["default", "all", "custom"]


class UnsupportedDefaultSelectionError(ValueError):
    """The release declares a default selection this harness cannot read."""


def make_default_selection(groups: Iterable[str]) -> dict[str, Any]:
    """The ``metadata.json`` value declaring ``groups`` as a release's default selection."""
    group_list = sorted({validate_group_name(group) for group in groups})
    if not group_list:
        raise ValueError("A default selection needs at least one group")
    return {"version": DEFAULT_SELECTION_VERSION, "groups": group_list}


def parse_default_selection(raw: Any) -> tuple[str, ...] | None:
    """The default groups a release declares, or None when it declares none (every problem).

    Raises UnsupportedDefaultSelectionError for anything but a well-formed version 1
    declaration, so a newer form is never half understood.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict) or raw.get("version") != DEFAULT_SELECTION_VERSION:
        version = raw.get("version") if isinstance(raw, dict) else None
        raise UnsupportedDefaultSelectionError(
            f"the release declares a default selection in a format this harness does not support "
            f"(version {version!r}; this harness supports version {DEFAULT_SELECTION_VERSION})"
        )
    if set(raw) != {"version", "groups"}:
        raise UnsupportedDefaultSelectionError(
            f"the release's default selection has fields this harness does not support: "
            f"{sorted(set(raw) - {'version', 'groups'})}"
        )
    groups = raw["groups"]
    if not isinstance(groups, list) or not groups or not all(isinstance(group, str) for group in groups):
        raise UnsupportedDefaultSelectionError("the release's default selection has no valid group list")
    return tuple(groups)


@dataclass(frozen=True)
class ProblemSelection:
    """The problems a run loads, and how they were chosen.

    kind is ``default`` when no groups were named (the release's default selection, or
    every problem for a release that declares none), ``all`` for every problem on request,
    and ``custom`` when groups were named.
    """

    kind: SelectionKind
    #: Groups selected, or None for every group.
    groups: tuple[str, ...] | None = None
    #: Groups removed from ``groups`` (or from every group).
    excluded: tuple[str, ...] = ()
    #: True when the release's default selection could not be read and every problem was loaded instead.
    fallback: bool = False

    def includes(self, group: str) -> bool:
        return (self.groups is None or group in self.groups) and group not in self.excluded

    @property
    def name_suffix(self) -> str:
        """Added after the release in output names, so runs of different selections never share files.

        Empty for the default selection, so its outputs keep their usual names.
        """
        if self.kind == "default":
            return ""
        if self.kind == "all" and not self.excluded:
            return "-all"
        key = json.dumps(
            {"groups": sorted(self.groups) if self.groups is not None else None, "excluded": sorted(self.excluded)},
            sort_keys=True,
        )
        return "-groups-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]

    def describe(self) -> str:
        text = "every group" if self.groups is None else "groups " + ", ".join(self.groups)
        if self.excluded:
            text += " except " + ", ".join(self.excluded)
        return text

    def summary(self, release: str, problem_count: int) -> str:
        """One line for run logs, such as ``release 2026-3, default selection (groups ...): 139 problems``."""
        how = {"default": "default selection", "all": "every problem", "custom": "chosen groups"}[self.kind]
        if self.fallback:
            how = "every problem (the release's default selection could not be read)"
        return f"release {release}, {how} ({self.describe()}): {problem_count} problems"

    def to_metadata(self) -> dict[str, Any]:
        """Recorded in solution archives and telemetry."""
        return {
            "kind": self.kind,
            "groups": list(self.groups) if self.groups is not None else None,
            "excluded": list(self.excluded),
            "fallback": self.fallback,
        }

    def same_problems_as(self, recorded: dict[str, Any]) -> bool:
        """Whether a selection recorded by ``to_metadata`` chooses the same problems as this one."""
        groups = recorded.get("groups")
        return (
            (None if groups is None else sorted(groups)) == (None if self.groups is None else sorted(self.groups))
            and sorted(recorded.get("excluded") or []) == sorted(self.excluded)
            and recorded.get("kind") == self.kind
        )


def resolve_selection(
    raw_default: Any,
    *,
    include: Iterable[str] | None = None,
    exclude: Iterable[str] | None = None,
    all_groups: bool = False,
    strict: bool = False,
) -> ProblemSelection:
    """Decide which problems to load.

    Args:
        raw_default: The release's ``default_selection`` from its metadata, or None.
        include: Load exactly these groups, whatever the default.
        exclude: Remove these groups from the default selection (or from every group
            with ``all_groups``).
        all_groups: Start from every problem instead of the default selection.
        strict: What to do with a default selection this harness cannot read. False
            loads every problem and logs a warning; True raises
            UnsupportedDefaultSelectionError before any work starts. Callers that start
            expensive work, such as agent runs, pass True.
    """
    include = tuple(validate_group_name(group) for group in include or ())
    exclude = tuple(validate_group_name(group) for group in exclude or ())
    if include and exclude:
        raise ValueError("Name groups to include or to exclude, not both")
    if include and all_groups:
        raise ValueError("Naming groups to include already chooses the problems; drop all_groups")

    if include:
        return ProblemSelection(kind="custom", groups=include)

    if all_groups:
        base = ProblemSelection(kind="all")
    else:
        try:
            default_groups = parse_default_selection(raw_default)
        except UnsupportedDefaultSelectionError as e:
            if strict:
                raise UnsupportedDefaultSelectionError(
                    f"Cannot run this release's default problems: {e}. Upgrade compute-eval, or choose the "
                    f"problems yourself with --all-groups or --include."
                ) from e
            LOGGER.warning(
                "%s. Loading EVERY problem in the release instead. Upgrade compute-eval to run the "
                "release's default selection; results from this run are not a ComputeEval score.",
                str(e).capitalize(),
            )
            base = ProblemSelection(kind="all", fallback=True)
        else:
            base = ProblemSelection(kind="default", groups=default_groups)

    if exclude:
        return ProblemSelection(kind="custom", groups=base.groups, excluded=exclude, fallback=base.fallback)
    return base
