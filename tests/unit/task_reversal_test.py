from typing import TYPE_CHECKING, Final

import pytest
import torch

from glassformer.config import TaskParams
from glassformer.task import ReversalTask, SampleBatch

if TYPE_CHECKING:
    from collections.abc import Sequence

MANUAL_SEED: Final = 17

TOKENS_ROW_IDX_1: Final[Sequence[int]] = (2, 5, 2, 9, 2, 2, 1, 3, 10, 3, 1, 2, 2, 9, 2, 5)


INP_SEQ_LEN = ReversalTask.INP_SEQ_LEN
SEP_TOKEN = ReversalTask.SEP_TOKEN
SEQ_LEN = ReversalTask.SEQ_LEN


@pytest.fixture
def task() -> ReversalTask:
    return ReversalTask(
        TaskParams(
            name="reversal",
            vocab_size=ReversalTask.VOCAB_SIZE,
            seq_len=ReversalTask.SEQ_LEN,
        ),
    )


@pytest.mark.parametrize("batch_size", [7, 64])
@pytest.mark.default_generator(seed=MANUAL_SEED)
def test_sample_batch(batch_size: int, task_batch: SampleBatch):
    tokens, targets, masks = task_batch

    # * Assert Data
    #   - SEP_TOKEN at position INP_SEQ_LEN in tokens
    assert torch.equal(tokens[:, INP_SEQ_LEN], torch.full((batch_size,), SEP_TOKEN))
    #   - SEP_TOKEN at position INP_SEQ_LEN - 1 in targets
    assert torch.equal(targets[:, INP_SEQ_LEN - 1], torch.full((batch_size,), SEP_TOKEN))
    #   - xs equals flip(ys)
    assert torch.equal(tokens[:, :INP_SEQ_LEN], torch.flip(targets[:, INP_SEQ_LEN:], dims=[1]))
    # * Assert Mask
    #   - last INP_SEQ_LEN elems only are True in each row
    assert torch.equal(torch.sum(masks, dim=1), torch.full((batch_size,), INP_SEQ_LEN))
    assert torch.equal(torch.sum(masks[:, INP_SEQ_LEN:], dim=1), torch.full((batch_size,), INP_SEQ_LEN))
    # * Test exact data for given random seed
    assert torch.equal(tokens[1, :], torch.as_tensor(TOKENS_ROW_IDX_1))
