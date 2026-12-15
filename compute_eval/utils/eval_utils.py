import re
import shutil
import subprocess
import threading
from dataclasses import dataclass

_ncu_perm_error_shown = False
_ncu_perm_error_lock = threading.Lock()


@dataclass
class GpuInfo:
    num_gpus: int
    compute_capability: tuple[int, int] | None
    is_datacenter_gpu: bool
    #: Total memory of the first GPU in MiB, or None when it is not known.
    memory_mib: int | None = None


#: nvidia-smi query that parse_gpu_info reads (one CSV line per GPU).
GPU_QUERY_ARGS = ["--query-gpu=compute_cap,name,memory.total", "--format=csv,noheader"]


def has_enough_gpu_memory(min_gpu_memory_gib: float | None, gpu: GpuInfo | None) -> bool:
    """False only when the GPU's total memory is known and below the problem's minimum."""
    if min_gpu_memory_gib is None or gpu is None or gpu.memory_mib is None:
        return True
    return gpu.memory_mib >= min_gpu_memory_gib * 1024


# noinspection PyBroadException
def _run(cmd) -> str | None:
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
        return p.stdout.strip()
    except Exception:
        return None


def _parse_nvcc_version(text):
    m = re.search(r"(?i)\bV(\d+\.\d+\.\d+)\b", text)
    return m.group(1) if m else None


def get_nvcc_version() -> str | None:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return None
    out = _run([nvcc, "--version"])
    return _parse_nvcc_version(out)


def parse_semver(version: str | None) -> tuple[int, int, int] | None:
    if version is None:
        return None

    m = re.match(r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?", version)
    if not m:
        return None

    major, minor, patch = m.groups()
    return int(major), int(minor or 0), int(patch or 0)


def _is_datacenter_gpu(gpu_name: str) -> bool:
    """
    Heuristic to determine if GPU is datacenter-class.
    """
    name_upper = gpu_name.upper()
    datacenter_patterns = [
        "A100",
        "A40",
        "A30",
        "A16",
        "A10",
        "A2",
        "H100",
        "H200",
        "GH200",
        "B100",
        "B200",
        "GB200",
        "B300",
        "GB300",
        "GB10",
        "V100",
        "L40S",
        "L40",
        "L4",
    ]

    return any(pattern in name_upper for pattern in datacenter_patterns)


def parse_gpu_info(output: str) -> GpuInfo | None:
    # Filter lines to only include valid CSV format (starts with digit.digit)
    csv_pattern = re.compile(r"^\d+\.\d+,")

    lines = [line.strip() for line in output.strip().split("\n") if line.strip() and csv_pattern.match(line.strip())]

    if not lines:
        return None

    num_gpus = len(lines)

    # Parse first GPU (primary)
    first_line = lines[0]
    parts = [p.strip() for p in first_line.split(",")]

    if len(parts) < 2:
        return None

    # A third column is memory.total ("48895 MiB", or "[N/A]" on integrated GPUs).
    memory_mib = None
    if len(parts) >= 3:
        memory = re.fullmatch(r"(\d+)(?:\s*MiB)?", parts[-1])
        memory_mib = int(memory.group(1)) if memory else None
        parts = parts[:-1]

    cc_str, gpu_name = parts[0], ", ".join(parts[1:])

    # Parse compute capability (e.g., "8.0" -> (8, 0))
    try:
        major, minor = cc_str.split(".")
        compute_capability = (int(major), int(minor))
    except (ValueError, AttributeError):
        compute_capability = None

    is_datacenter = _is_datacenter_gpu(gpu_name)

    return GpuInfo(
        num_gpus=num_gpus,
        compute_capability=compute_capability,
        is_datacenter_gpu=is_datacenter,
        memory_mib=memory_mib,
    )
