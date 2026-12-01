"""The trained reversal model solves the task by attending to mirror positions.

The answer digit predicted at query position q is input digit
SEQ_LEN - 1 - q, so the attention of each answer row should sit on that key.
This shows as an anti-diagonal in the lower half of the attention heatmap.
"""

import logging
from pathlib import Path
from typing import Final

import pytest
import torch

from glassformer.model import Transformer
from glassformer.task import ReversalTask, get_task

log = logging.getLogger(__name__)

DIR: Final = Path("runs") / "reversal"
N_SAMPLES: Final = 128
MANUAL_SEED: Final = 7
MIN_MIRROR_WEIGHT: Final = 0.9

ANSWER_QUERIES: Final = range(ReversalTask.INP_SEQ_LEN, ReversalTask.SEQ_LEN)


@pytest.fixture(scope="module")
def trained() -> Transformer:
    return Transformer.load_transformer_from_dir(DIR)


def mirror_weights(transformer: Transformer) -> torch.Tensor:
    """Return each answer query's batch-mean attention on its mirror key.

    Shape (len(ANSWER_QUERIES),), for layer 0, head 0.
    """
    task = get_task(transformer.task_params)
    generator = torch.Generator().manual_seed(MANUAL_SEED)
    tokens, _, _ = task.sample_batch(N_SAMPLES, generator)
    with torch.no_grad():
        pattern = transformer(tokens).patterns[0].mean(dim=0)  # (head, query, key)
    queries = torch.tensor(ANSWER_QUERIES)
    mirrors = ReversalTask.SEQ_LEN - 1 - queries
    return pattern[0, queries, mirrors]


def test_trained_attends_to_mirror(trained: Transformer):
    weights = mirror_weights(trained)
    log.info("trained mirror weights: %s", weights)
    assert bool((weights > MIN_MIRROR_WEIGHT).all())


def test_untrained_does_not_attend_to_mirror(trained: Transformer):
    """The control: a fresh model with the same config fails the check above."""
    torch.manual_seed(MANUAL_SEED)  # pyright: ignore[reportUnknownMemberType]
    untrained = Transformer(trained.task_params, trained.model_params)
    weights = mirror_weights(untrained)
    log.info("untrained mirror weights: %s", weights)
    assert bool((weights < MIN_MIRROR_WEIGHT).all())
