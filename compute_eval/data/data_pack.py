import hashlib
import io
import json
import logging
import os
import tarfile
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Generator, Iterable
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, Field, TypeAdapter

from compute_eval.data.data_model import (
    INTERNAL_RELEASE,
    CudaCppProblem,
    CudaPythonProblem,
    FileSolution,
    PatchSolution,
    Problem,
    ReleaseVersion,
    Solution,
    ValidGroup,
)
from compute_eval.data.selection import ProblemSelection, resolve_selection

# HuggingFace dataset layout. The harness knows only these path rules, never
# the list of releases or which one is current:
#   - no release requested: the current release, at data/
#   - release requested: data/archive/<release>/, always; the current release is
#     published there too, so a pin never drifts when a newer release ships
# Each directory holds problems.jsonl (every problem in the release) and a
# metadata.json naming its release and, from 2026.3, its default selection.
LOGGER = logging.getLogger(__name__)

_HF_REPO_ID = "nvidia/compute-eval"
_HF_CURRENT_DIR = "data"
_HF_ARCHIVE_DIR = "data/archive"


def _hf_release_dir(release: ReleaseVersion | None) -> str:
    return _HF_CURRENT_DIR if release is None else f"{_HF_ARCHIVE_DIR}/{release}"


class _NotOnHuggingFace(ValueError):
    """A file is definitely absent from the dataset (not a network failure)."""


class DatapackMetadata(BaseModel):
    release: ReleaseVersion
    total_count: int
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    description: str | None = None


class ProblemDatapackMetadata(DatapackMetadata):
    task_id_hashes: dict[str, str] = Field(default_factory=dict)
    # The problems a run loads when it names no groups; see compute_eval.data.selection.
    # Kept as raw JSON so a newer declaration never fails to load, only to apply.
    default_selection: dict[str, Any] | None = None


class SolutionDatapackMetadata(DatapackMetadata):
    groups: list[ValidGroup] | None = None
    # How the problems were chosen (ProblemSelection.to_metadata), from 2026.3.
    selection: dict[str, Any] | None = None


class Datapack(ABC):
    _metadata_class: type[DatapackMetadata] = DatapackMetadata
    _data_filename = "data.jsonl"

    def __init__(self, path: str | Path):
        self._path = Path(os.path.expanduser(path))
        self._tar = None
        self._metadata = None

    def __enter__(self):
        if self._tar is not None:
            raise RuntimeError("DatapackReader is already open")

        self._tar = tarfile.open(self._path, "r:gz")
        return self

    def __exit__(self, *args):
        if self._tar:
            self._tar.close()
            self._tar = None

    @property
    def metadata(self) -> DatapackMetadata:
        if self._metadata is None:
            with tarfile.open(self._path, "r:gz") as tar:
                try:
                    f = tar.extractfile("metadata.json")
                    if f is None:
                        raise ValueError("metadata.json not found in data pack")

                    self._metadata = self._metadata_class.model_validate_json(f.read().decode("utf-8"))
                except KeyError as e:
                    raise ValueError(f"Invalid data pack: missing metadata.json in {self._path}") from e
        return self._metadata

    @abstractmethod
    def read_items(self) -> Generator[BaseModel, None, None]:
        pass

    def _stream(self) -> Generator[dict, None, None]:
        if self._tar is None:
            raise RuntimeError("DatapackReader must be used as a context manager")

        try:
            f = self._tar.extractfile(self._data_filename)
            if f is None:
                raise ValueError(f"{self._data_filename} not found in data pack")
        except KeyError as e:
            raise ValueError(f"Invalid data pack: missing {self._data_filename} in {self._path}") from e

        text_stream = io.TextIOWrapper(f, encoding="utf-8")
        for line in text_stream:
            if any(not ch.isspace() for ch in line):
                yield json.loads(line, strict=False)

    @classmethod
    def _write_item(cls, item: BaseModel, file, metadata: DatapackMetadata) -> str:
        """
        Write a single item and update metadata as needed.

        Returns the written line for use by subclasses.
        """
        line = item.model_dump_json(serialize_as_any=True) + "\n"
        file.write(line)
        metadata.total_count += 1

        return line

    @classmethod
    def create(
        cls,
        file_path: str | Path,
        items: Iterable[BaseModel],
        release: ReleaseVersion,
        description: str | None = None,
        **metadata_kwargs,
    ):
        file_path = Path(os.path.expanduser(file_path))

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as tmp:
            tmp_path = tmp.name

            try:
                # Create metadata instance that will be built up
                metadata = cls._metadata_class(
                    release=release,
                    total_count=0,
                    created_at=datetime.now().isoformat(),
                    description=description,
                    **metadata_kwargs,  # type: ignore
                )

                for item in items:
                    cls._write_item(item, tmp, metadata)

                tmp.flush()

                # Create the tar.gz data pack
                with tarfile.open(file_path, "w:gz") as tar:
                    metadata_bytes = metadata.model_dump_json(indent=2).encode("utf-8")
                    metadata_info = tarfile.TarInfo(name="metadata.json")
                    metadata_info.size = len(metadata_bytes)
                    tar.addfile(metadata_info, io.BytesIO(metadata_bytes))
                    tar.add(tmp_path, arcname=cls._data_filename)

            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)


class ProblemDatapack(Datapack):
    _metadata_class = ProblemDatapackMetadata
    _data_filename = "problems.jsonl"
    _adapter = TypeAdapter(Annotated[CudaCppProblem | CudaPythonProblem, Field(discriminator="type")])

    def __init__(
        self,
        path: str | Path,
        *,
        include: list[ValidGroup] | None = None,
        exclude: list[ValidGroup] | None = None,
        all_groups: bool = False,
        strict_default: bool = False,
    ):
        super().__init__(path)
        self._init_selection(include, exclude, all_groups, strict_default)

    def _init_selection(
        self,
        include: list[ValidGroup] | None,
        exclude: list[ValidGroup] | None,
        all_groups: bool,
        strict_default: bool,
    ) -> None:
        # Check the arguments now, so a bad combination fails before anything is
        # downloaded. The selection itself needs the release's metadata.
        resolve_selection(None, include=include, exclude=exclude, all_groups=all_groups)
        self._selection_args = dict(include=include, exclude=exclude, all_groups=all_groups, strict=strict_default)
        self._selection: ProblemSelection | None = None

    def __enter__(self):
        super().__enter__()
        try:
            self.selection  # noqa: B018 - resolve now, so an unreadable default fails before any work
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def _raw_default_selection(self) -> dict[str, Any] | None:
        return self.metadata.default_selection

    @property
    def selection(self) -> ProblemSelection:
        """The problems read_items yields: the release's default selection unless groups were named."""
        if self._selection is None:
            self._selection = resolve_selection(self._raw_default_selection(), **self._selection_args)
        return self._selection

    @property
    def metadata(self) -> ProblemDatapackMetadata:
        return super().metadata  # type: ignore

    def read_items(self) -> Generator[Problem, None, None]:
        """Read the problems in this datapack's selection (see ``selection``)."""
        yield from self._select(self._adapter.validate_python(item) for item in self._stream())

    def _select(self, problems: Iterable[Problem]) -> Generator[Problem, None, None]:
        selection = self.selection
        seen: set[str] = set()
        for problem in problems:
            if selection.includes(problem.group):
                seen.add(problem.group)
                yield problem
        missing = sorted(set(selection.groups or ()) - set(selection.excluded) - seen)
        if missing:
            LOGGER.warning(
                "No problems found in group(s) %s; check the group names and the release.", ", ".join(missing)
            )

    @classmethod
    def _write_item(cls, item: Problem, file, metadata: ProblemDatapackMetadata) -> str:
        if item.task_id in metadata.task_id_hashes:
            raise ValueError(f"Duplicate task_id found when writing problem datapack: {item.task_id}")

        item = item.model_copy(update={"prompt": item.render_prompt()})
        line = super()._write_item(item, file, metadata)
        problem_hash = hashlib.md5(line.encode("utf-8"), usedforsecurity=False).hexdigest()
        metadata.task_id_hashes[item.task_id] = problem_hash

        return line

    @classmethod
    def from_huggingface(
        cls,
        release: ReleaseVersion | None = None,
        *,
        hf_revision: str | None = None,
        include: list[ValidGroup] | None = None,
        exclude: list[ValidGroup] | None = None,
        all_groups: bool = False,
        strict_default: bool = False,
        token: str | None = None,
    ) -> "_HuggingFaceProblemDatapack":
        """Load problems from the HuggingFace dataset (nvidia/compute-eval).

        Results are cached locally by huggingface_hub. Requires compute-eval[eval].

        Args:
            release: Release to load, such as ``"2026-2"``. ``None`` loads the
                current release. A named release always loads from the dataset's
                archive, so it never changes when a newer release ships.
            hf_revision: Pin the dataset to this HuggingFace commit hash, branch, or
                tag for bit-exact reproducibility. ``None`` uses the latest commit.
                Combined with ``release``, that release must exist at this revision.
            include: Load only these groups, whatever the release's default selection.
            exclude: Leave these groups out of the default selection (or out of
                every group with ``all_groups``).
            all_groups: Load every problem instead of the release's default selection.
            strict_default: Raise instead of loading every problem when the release
                declares a default selection this harness cannot read.
            token: Optional HuggingFace API token (dataset is public).
        """
        return _HuggingFaceProblemDatapack(
            release,
            hf_revision=hf_revision,
            include=include,
            exclude=exclude,
            all_groups=all_groups,
            strict_default=strict_default,
            token=token,
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        release: ReleaseVersion | None = None,
        *,
        include: list[ValidGroup] | None = None,
        exclude: list[ValidGroup] | None = None,
        all_groups: bool = False,
        strict_default: bool = False,
    ) -> "ProblemDatapack":
        """Load problems from a local .tar.gz datapack file.

        Args:
            path: Path to the .tar.gz datapack file.
            release: Expected release version. Raises ValueError if the file's
                embedded release does not match. ``None`` accepts any release.
            include: Load only these groups, whatever the release's default selection.
            exclude: Leave these groups out of the default selection (or out of
                every group with ``all_groups``).
            all_groups: Load every problem instead of the release's default selection.
            strict_default: Raise instead of loading every problem when the release
                declares a default selection this harness cannot read.
        """
        dp = cls(path, include=include, exclude=exclude, all_groups=all_groups, strict_default=strict_default)
        if release is not None and dp.metadata.release != release:
            raise ValueError(
                f"Problems datapack release '{dp.metadata.release}' does not match requested release '{release}'."
            )
        return dp

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        *,
        release: ReleaseVersion | None = None,
        include: list[ValidGroup] | None = None,
        exclude: list[ValidGroup] | None = None,
        all_groups: bool = False,
        strict_default: bool = False,
    ) -> "_DirectoryProblemDatapack":
        """Load problems directly from a source YAML directory tree.

        Reads problem-spec.yaml + context/ + test/ + solution/ per problem dir.
        Baseline solutions are always attached. Intended for CI and local authoring.

        Args:
            directory: Root directory containing problem subdirectories.
            release: Only load problems tagged with this release. ``None`` (or
                ``"internal"``) loads every problem, released or not.
            include: Load only these groups, whatever the release's default selection.
            exclude: Leave these groups out of the default selection (or out of
                every group with ``all_groups``).
            all_groups: Load every problem instead of the release's default selection.
            strict_default: Raise instead of loading every problem when the release
                declares a default selection this harness cannot read.
        """
        return _DirectoryProblemDatapack(
            directory,
            release=release or INTERNAL_RELEASE,
            include=include,
            exclude=exclude,
            all_groups=all_groups,
            strict_default=strict_default,
        )


class _HuggingFaceProblemDatapack(ProblemDatapack):
    """Loads problems from the HuggingFace dataset via huggingface_hub (cached locally)."""

    def __init__(
        self,
        release: ReleaseVersion | None = None,
        *,
        hf_revision: str | None = None,
        include: list[ValidGroup] | None = None,
        exclude: list[ValidGroup] | None = None,
        all_groups: bool = False,
        strict_default: bool = False,
        token: str | None = None,
    ):
        self._path = None
        self._tar = None
        self._metadata = None
        self._file = None
        self._init_selection(include, exclude, all_groups, strict_default)
        self._raw_default: dict[str, Any] | None = None
        self._release = release
        self._hf_revision = hf_revision
        self._token = token
        # The release actually loaded, read from the dataset's metadata.json.
        self._loaded_release: ReleaseVersion | None = None

    def _describe(self) -> str:
        what = f"release '{self._release}'" if self._release is not None else "the current release"
        if self._hf_revision is not None:
            what += f" at revision '{self._hf_revision}'"
        return what

    def _download(self, filename: str) -> str:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError, RevisionNotFoundError

        kwargs = dict(
            repo_id=_HF_REPO_ID,
            filename=filename,
            repo_type="dataset",
            revision=self._hf_revision,
            token=self._token,
        )
        try:
            return hf_hub_download(**kwargs)
        except RevisionNotFoundError as e:
            raise ValueError(f"HuggingFace revision '{self._hf_revision}' does not exist in {_HF_REPO_ID}.") from e
        except EntryNotFoundError as e:
            if isinstance(e, LocalEntryNotFoundError):
                # Offline and not cached; handled below like any other network failure.
                network_err: Exception = e
            else:
                raise _NotOnHuggingFace(
                    f"Could not find {self._describe()} on HuggingFace: {_HF_REPO_ID} has no {filename}."
                ) from e
        except Exception as e:
            network_err = e
        try:
            return hf_hub_download(**kwargs, local_files_only=True)
        except Exception:
            raise RuntimeError(
                f"Failed to reach HuggingFace and no cached copy found for {self._describe()}. "
                f"Pre-warm the huggingface_hub cache on a machine with network access using "
                f"huggingface_hub.hf_hub_download."
            ) from network_err

    def __enter__(self):
        try:
            import huggingface_hub  # noqa: F401
        except ImportError as e:
            raise ImportError("huggingface_hub is required: pip install compute-eval") from e

        release_dir = _hf_release_dir(self._release)
        try:
            metadata_path = self._download(f"{release_dir}/metadata.json")
        except _NotOnHuggingFace:
            # Before 2026.3, the current release was published only in data/, so a
            # release pinned at the revision that published it is not archived there.
            # At a pinned revision data/ cannot change, so it is safe to use when it
            # holds the requested release.
            if self._release is None or self._hf_revision is None:
                raise
            current_metadata_path = self._download(f"{_HF_CURRENT_DIR}/metadata.json")
            with open(current_metadata_path, encoding="utf-8") as f:
                if json.load(f)["release"] != self._release:
                    raise
            release_dir, metadata_path = _HF_CURRENT_DIR, current_metadata_path
        with open(metadata_path, encoding="utf-8") as f:
            release_metadata = json.load(f)
        loaded_release = release_metadata["release"]
        if self._release is not None and loaded_release != self._release:
            raise ValueError(
                f"HuggingFace dataset is inconsistent: {release_dir}/metadata.json names release "
                f"'{loaded_release}', expected '{self._release}'."
            )
        self._loaded_release = loaded_release
        self._raw_default = release_metadata.get("default_selection")
        self.selection  # noqa: B018 - resolve now, so an unreadable default fails before the download
        self._file = open(self._download(f"{release_dir}/problems.jsonl"), encoding="utf-8")
        return self

    def __exit__(self, *args):
        if self._file:
            self._file.close()
            self._file = None

    def _stream(self) -> Generator[dict, None, None]:
        if self._file is None:
            raise RuntimeError("Must be used as a context manager")
        self._file.seek(0)
        for line in self._file:
            if any(not ch.isspace() for ch in line):
                yield json.loads(line, strict=False)

    @property
    def metadata(self) -> ProblemDatapackMetadata:
        if self._metadata is not None:
            return self._metadata
        if self._file is None:
            raise RuntimeError("Must be used as a context manager to access metadata")
        self._file.seek(0)
        count = 0
        hashes = {}
        for line in self._file:
            if any(not ch.isspace() for ch in line):
                item = json.loads(line, strict=False)
                hashes[item["task_id"]] = hashlib.md5(line.encode("utf-8"), usedforsecurity=False).hexdigest()
                count += 1
        self._file.seek(0)
        self._metadata = ProblemDatapackMetadata(
            release=self._loaded_release,
            total_count=count,
            description=None,
            task_id_hashes=hashes,
            default_selection=self._raw_default,
        )
        return self._metadata

    def _raw_default_selection(self) -> dict[str, Any] | None:
        # From metadata.json, without scanning problems.jsonl as metadata does.
        return self._raw_default


class _DirectoryProblemDatapack(ProblemDatapack):
    """Loads problems from a local source directory tree of YAML problem specs."""

    def __init__(
        self,
        directory: str | Path,
        *,
        release: ReleaseVersion = INTERNAL_RELEASE,
        include: list[ValidGroup] | None = None,
        exclude: list[ValidGroup] | None = None,
        all_groups: bool = False,
        strict_default: bool = False,
    ):
        self._path = None
        self._tar = None
        self._metadata = None
        self._init_selection(include, exclude, all_groups, strict_default)
        self._directory = Path(directory)
        self._release = release

    def __enter__(self):
        if not self._directory.is_dir():
            raise ValueError(f"Directory not found: {self._directory}")
        return self

    def _raw_default_selection(self) -> dict[str, Any] | None:
        # A source tree declares no default selection: it loads every problem of the
        # release (or every problem), narrowed only by the groups named.
        return None

    def __exit__(self, *args):
        pass

    def _matches_release(self, problem: Problem) -> bool:
        if self._release == INTERNAL_RELEASE:
            return True
        return self._release in problem.metadata.releases

    def _iter_problems(self) -> Generator[Problem, None, None]:
        from compute_eval.data.loaders import _find_problem_dirs, load_problem_dir

        for problem_dir in _find_problem_dirs(self._directory):
            try:
                problem, solution = load_problem_dir(problem_dir)
            except Exception as e:
                raise RuntimeError(f"Error loading problem from '{problem_dir}': {e}") from e
            if self._matches_release(problem):
                problem.baseline_solution = solution
                yield problem

    def read_items(self) -> Generator[Problem, None, None]:
        yield from self._select(self._iter_problems())

    @property
    def metadata(self) -> ProblemDatapackMetadata:
        if self._metadata is not None:
            return self._metadata
        count = 0
        hashes = {}
        selection = self.selection
        for problem in self._iter_problems():
            if not selection.includes(problem.group):
                continue
            problem = problem.model_copy(update={"prompt": problem.render_prompt()})
            line = problem.model_dump_json(serialize_as_any=True) + "\n"
            hashes[problem.task_id] = hashlib.md5(line.encode("utf-8"), usedforsecurity=False).hexdigest()
            count += 1
        self._metadata = ProblemDatapackMetadata(
            release=self._release,
            total_count=count,
            description=None,
            task_id_hashes=hashes,
        )
        return self._metadata


class SolutionDatapack(Datapack):
    _metadata_class = SolutionDatapackMetadata
    _data_filename = "solutions.jsonl"
    _adapter = TypeAdapter(Annotated[FileSolution | PatchSolution, Field(discriminator="type")])

    def __init__(self, path: str | Path):
        super().__init__(path)

    @property
    def metadata(self) -> SolutionDatapackMetadata:
        return super().metadata  # type: ignore

    def read_items(self) -> Generator[Solution, None, None]:
        for s in (self._adapter.validate_python(item) for item in self._stream()):
            s.datapack_name = self._path.name.replace("-solutions.tar.gz", "")  # type: ignore
            yield s


def open_problem_datapack(
    release: ReleaseVersion | None = None,
    source: str | Path | None = None,
    *,
    hf_revision: str | None = None,
    include: list[ValidGroup] | None = None,
    exclude: list[ValidGroup] | None = None,
    all_groups: bool = False,
    strict_default: bool = False,
    token: str | None = None,
) -> ProblemDatapack:
    """Return a ProblemDatapack context manager for the given source.

    The release actually loaded is ``datapack.metadata.release``; when ``release``
    is None it names whichever release was current.

    Args:
        release: Release to load. ``None`` means the current release when loading
            from HuggingFace, any release for a ``.tar.gz`` file, and every
            problem for a directory.
        source: Where to load problems from. ``None`` loads from HuggingFace
            (nvidia/compute-eval). A path ending in ``.tar.gz`` opens that
            datapack file directly. Any other path is treated as a directory
            of YAML problem specs.
        hf_revision: HuggingFace commit hash, branch, or tag to pin the dataset to
            (only used when source is None).
        include, exclude, all_groups, strict_default: Which problems to load; see
            ``ProblemDatapack.from_huggingface``.
        token: Optional HuggingFace API token (only used when source is None).
    """
    if source is None:
        return ProblemDatapack.from_huggingface(
            release,
            hf_revision=hf_revision,
            include=include,
            exclude=exclude,
            all_groups=all_groups,
            strict_default=strict_default,
            token=token,
        )

    if hf_revision is not None:
        raise ValueError("hf_revision only applies when loading from HuggingFace, not from a local problems source.")

    selection = dict(include=include, exclude=exclude, all_groups=all_groups, strict_default=strict_default)
    source = Path(source)
    if source.name.endswith(".tar.gz"):
        if not source.exists():
            raise FileNotFoundError(f"Problems datapack not found: {source}")
        return ProblemDatapack.from_file(source, release, **selection)

    if not source.is_dir():
        raise ValueError(f"Problems source must be a .tar.gz file or an existing directory: {source}")

    return ProblemDatapack.from_directory(source, release=release, **selection)
