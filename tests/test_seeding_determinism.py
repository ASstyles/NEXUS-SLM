"""Deterministic seeding unit tests for Phase 1 reproducibility."""

from __future__ import annotations

import os
import random

import numpy as np
import torch

from nexus.research_runner import seed_everything
from src.utils.seeding import (
    CANONICAL_FIVE_SEEDS,
    EXECUTION_FIVE_SEEDS,
    configure_deterministic_seeds,
    make_dataloader_worker_init_fn,
    make_numpy_rng,
    make_python_rng,
    make_torch_generator,
)


def test_five_seed_constants():
    assert CANONICAL_FIVE_SEEDS == (7, 42, 99, 1337, 2026)
    assert EXECUTION_FIVE_SEEDS == (42, 1337, 2026, 7, 99)
    assert set(CANONICAL_FIVE_SEEDS) == set(EXECUTION_FIVE_SEEDS)


def test_configure_deterministic_seeds_reproducible():
    cfg1 = configure_deterministic_seeds(7)
    assert cfg1.seed == 7
    assert cfg1.deterministic_cudnn is True
    assert cfg1.use_deterministic_algorithms is True
    assert os.environ.get("PYTHONHASHSEED") == "7"
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"

    py1 = [random.random() for _ in range(5)]
    np1 = np.random.rand(5).tolist()
    t1 = torch.rand(5).tolist()

    cfg2 = configure_deterministic_seeds(7)
    assert cfg2.to_dict()["seed"] == 7
    py2 = [random.random() for _ in range(5)]
    np2 = np.random.rand(5).tolist()
    t2 = torch.rand(5).tolist()

    assert py1 == py2
    assert np1 == np2
    assert t1 == t2
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_isolated_generators_and_worker_init():
    assert [make_python_rng(99).random() for _ in range(3)] == [
        make_python_rng(99).random() for _ in range(3)
    ]
    assert np.allclose(make_numpy_rng(99).random(4), make_numpy_rng(99).random(4))

    g1 = make_torch_generator(99)
    g2 = make_torch_generator(99)
    assert torch.equal(torch.rand(4, generator=g1), torch.rand(4, generator=g2))

    worker_fn = make_dataloader_worker_init_fn(99)
    worker_fn(2)
    draw_a = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    worker_fn(2)
    draw_b = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    assert draw_a == draw_b


def test_research_runner_seed_everything_returns_snapshot():
    snap = seed_everything(2026)
    assert isinstance(snap, dict)
    assert snap["seed"] == 2026
    assert snap["python_hash_seed"] == "2026"
    assert snap["deterministic_cudnn"] is True
