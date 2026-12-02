from typing import Final, cast

import pytest
import torch

from glassformer.config import TaskParams
from glassformer.task import InductionTask, SampleBatch

SEED: Final = 19


@pytest.fixture
def task() -> InductionTask:
    return InductionTask(TaskParams(name="induction", vocab_size=50, seq_len=48))


@pytest.mark.default_generator(seed=SEED)
class TestInductionTask:
    """Test InductionTask.

    The mask covers the 2nd copy of the segment, minus its first token.
    """

    @pytest.mark.parametrize(
        "batch_size",
        [
            2,
            # 7,
            # 1024,
        ],
    )
    def test_induction_tast(self, task: InductionTask, task_batch: SampleBatch):
        # ! The mask covers the 2nd copy of the segment, minus its first token.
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
            unique = cast("torch.Tensor", segment.unique())  # pyright: ignore[reportUnknownMemberType]
            assert unique.numel() == length
