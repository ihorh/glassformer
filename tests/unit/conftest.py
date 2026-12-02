import logging
from typing import TYPE_CHECKING

import pytest
import torch

if TYPE_CHECKING:
    from collections.abc import Generator

    from glassformer.task import SampleBatch, Task

log = logging.getLogger(__name__)


@pytest.fixture
def default_generator(request: pytest.FixtureRequest) -> Generator[torch.Generator]:
    """Seed the global torch generator for one test."""
    yield from _seeded_global_generator(request)


@pytest.fixture(scope="module")
def module_generator(request: pytest.FixtureRequest) -> Generator[torch.Generator]:
    """Seed the global torch generator once, for a whole module."""
    yield from _seeded_global_generator(request)


def _seeded_global_generator(request: pytest.FixtureRequest) -> Generator[torch.Generator]:
    marker = request.node.get_closest_marker("default_generator")
    seed = marker.kwargs.get("seed") if marker else None

    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None

    log.info("Set seed for global torch generator: %d", seed)
    yield torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]
    log.info("Restore global torch generator previous state")

    torch.set_rng_state(torch_state)
    if cuda_states is not None:
        torch.cuda.set_rng_state_all(cuda_states)


@pytest.fixture
def task_batch(task: Task, batch_size: int, default_generator: torch.Generator) -> SampleBatch:
    batch = task.sample_batch(batch_size, default_generator)
    valid, error_msg = batch.is_valid_shape_and_dtypes((batch_size, task.task_params.seq_len))
    assert valid, error_msg
    return batch
