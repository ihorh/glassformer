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


SEEDS: Final = (
    0x915A_D2A7_3A8E_C695,
    0x899C_4EA9_5B4B_5C93,
    0xB6D8_EC69_2E55_4453,
)

SEG_LEN_MIN: Final = InductionTask.SEG_LEN_MIN
SEG_LEN_MAX: Final = InductionTask.SEG_LEN_MAX


@pytest.mark.parametrize(
    "batch_size",
    [pytest.param(4096, marks=pytest.mark.default_generator(seed=s), id=f"seed{i}") for i, s in enumerate(SEEDS)],
)
def test_induction_covers_full_range(task_batch: SampleBatch, task_params: TaskParams):
    tokens, targets, masks = task_batch

    seq_len = task_params.seq_len
    segm_len = masks.sum(dim=1) + 1
    pref_len = masks.int().argmax(dim=1) - segm_len

    assert torch.equal(unique(segm_len), torch.arange(SEG_LEN_MIN, SEG_LEN_MAX + 1))

    for length in range(SEG_LEN_MIN, SEG_LEN_MAX + 1):
        prefs = pref_len[segm_len == length]
        max_pref_len = seq_len - 2 * length
        # check only extreme prefix values
        assert (prefs == 0).any().bool()
        assert (prefs == max_pref_len).any().bool(), f"no max pref len for seg len {length}"

    assert ((tokens >= 0) & (tokens < task_params.vocab_size)).all()
    assert ((targets >= 0) & (targets < task_params.vocab_size)).all()

    first_tokens = tokens.gather(1, pref_len.unsqueeze(1))
    assert unique(first_tokens).numel() == task_params.vocab_size, "some tokens never start a segment"


def unique(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.unique()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
