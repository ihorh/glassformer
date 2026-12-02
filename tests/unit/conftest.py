import logging
from typing import TYPE_CHECKING

import pytest
import torch

if TYPE_CHECKING:
    from collections.abc import Generator

log = logging.getLogger(__name__)


@pytest.fixture(scope="class")
def default_generator(request: pytest.FixtureRequest) -> Generator[torch.Generator]:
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
