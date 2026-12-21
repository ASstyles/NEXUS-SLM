"""Centralized deterministic seed configuration across Python, NumPy, PyTorch, CUDA, and DataLoaders."""

from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional

import numpy as np

CANONICAL_FIVE_SEEDS = (7, 42, 99, 1337, 2026)
EXECUTION_FIVE_SEEDS = (42, 1337, 2026, 7, 99)


@dataclass(frozen=True)
class DeterministicSeedConfig:
    """Configuration snapshot documenting all controlled sources of randomness."""

    seed: int
    deterministic_cudnn: bool = True
    use_deterministic_algorithms: bool = True
    warn_only: bool = True
    cublas_workspace_config: str = ":4096:8"
    python_hash_seed: str = ""
    cuda_available: bool = False
    cuda_device_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def configure_deterministic_seeds(
    seed: int,
    *,
    deterministic: bool = True,
    warn_only: bool = True,
    cublas_workspace_config: str = ":4096:8",
) -> DeterministicSeedConfig:
    """Seed every stochastic subsystem used in training, shuffling, and evaluation.

    Covers:
    1. Python hash seed (`PYTHONHASHSEED`)
    2. Python stdlib `random`
    3. NumPy legacy & global generator (`np.random.seed`)
    4. PyTorch CPU generator (`torch.manual_seed`)
    5. PyTorch CUDA generators (`torch.cuda.manual_seed` & `manual_seed_all`)
    6. cuDNN deterministic kernels & benchmark flag
    7. cuBLAS workspace config (`CUBLAS_WORKSPACE_CONFIG`)
    8. PyTorch deterministic algorithms guard
    """
    seed_int = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    if deterministic and cublas_workspace_config:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = cublas_workspace_config

    random.seed(seed_int)
    np.random.seed(seed_int)

    cuda_avail = False
    cuda_count = 0
    try:
        import torch

        torch.manual_seed(seed_int)
        cuda_avail = bool(torch.cuda.is_available())
        if cuda_avail:
            cuda_count = int(torch.cuda.device_count())
            torch.cuda.manual_seed(seed_int)
            torch.cuda.manual_seed_all(seed_int)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = bool(deterministic)
            torch.backends.cudnn.benchmark = not bool(deterministic)
        if deterministic and hasattr(torch, "use_deterministic_algorithms"):
            try:
                torch.use_deterministic_algorithms(True, warn_only=warn_only)
            except TypeError:
                torch.use_deterministic_algorithms(True)
    except ImportError:
        pass

    return DeterministicSeedConfig(
        seed=seed_int,
        deterministic_cudnn=bool(deterministic),
        use_deterministic_algorithms=bool(deterministic),
        warn_only=bool(warn_only),
        cublas_workspace_config=cublas_workspace_config if deterministic else "",
        python_hash_seed=os.environ.get("PYTHONHASHSEED", str(seed_int)),
        cuda_available=cuda_avail,
        cuda_device_count=cuda_count,
    )


def make_python_rng(seed: int) -> random.Random:
    """Return an isolated Python Random instance for deterministic dataset shuffling."""
    return random.Random(int(seed))


def make_numpy_rng(seed: int) -> np.random.Generator:
    """Return an isolated NumPy Generator instance."""
    return np.random.default_rng(int(seed))


def make_torch_generator(seed: int, device: Optional[str] = None) -> Any:
    """Return an isolated seeded torch.Generator for DataLoader or sampling operations."""
    import torch

    gen = torch.Generator(device=device) if device else torch.Generator()
    gen.manual_seed(int(seed))
    return gen


def make_dataloader_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    """Return a deterministic worker_init_fn for PyTorch DataLoaders."""
    base = int(base_seed)

    def _init_worker(worker_id: int) -> None:
        worker_seed = (base + int(worker_id)) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        try:
            import torch

            torch.manual_seed(worker_seed)
        except ImportError:
            pass

    return _init_worker
