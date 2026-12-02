from typing import Final

import pytest
import torch

from glassformer.config import TaskParams
from glassformer.task import InductionTask, SampleBatch

SEED: Final = 19
VOCAB_SIZE: Final = 50


@pytest.fixture
def task_params() -> TaskParams:
    return TaskParams(name="induction", vocab_size=VOCAB_SIZE, seq_len=48)


@pytest.fixture
def task(task_params: TaskParams) -> InductionTask:
    return InductionTask(task_params)


@pytest.mark.parametrize("batch_size", [2, 7, 1024])
@pytest.mark.default_generator(seed=SEED)
def test_induction_task(task: InductionTask, task_batch: SampleBatch):
    """Test InductionTask.

    The mask covers the 2nd copy of the segment, minus its first token.
    """
    tokens, targets, masks = task_batch

    seq_len = task.task_params.seq_len
    segm_len = masks.sum(dim=1) + 1
    pref_len = masks.int().argmax(dim=1) - segm_len

    masks_padded = torch.nn.functional.pad(masks.bool(), (1, 0), value=False)
    change_from_false_to_true = (~masks_padded[:, :-1]) & masks_padded[:, 1:]
    assert (change_from_false_to_true.sum(dim=1) == 1).all().item(), (
        "Every row must have strictly 1 change from False to True"
    )

    # * For every masked q, `targets[q] == tokens[q - L + 1]
    positions = torch.arange(seq_len).expand_as(tokens)
    sources_idxs = (positions - (segm_len - 1).unsqueeze(1)).clamp(min=0)
    tokens_shr_by_segm_len_minus_one = tokens.gather(1, sources_idxs)
    assert torch.equal(tokens_shr_by_segm_len_minus_one[masks], targets[masks])

    # * segment must consist of unique tokens
    for row, start, length in zip(tokens, pref_len, segm_len, strict=True):
        segment = row[start : start + length]
        assert unique(segment).numel() == length


@pytest.mark.parametrize(
    ("seq_len", "vocab_size", "pattern"),
    [
        (50, 15, "induction needs vocab_size >= 16"),
        (31, 50, "induction needs seq_len >= 32"),
    ],
)
def test_induction_bad_params(seq_len: int, vocab_size: int, pattern: str):
    with pytest.raises(ValueError, match=pattern):
        InductionTask(TaskParams(name="induction", vocab_size=vocab_size, seq_len=seq_len))


def unique(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.unique()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
