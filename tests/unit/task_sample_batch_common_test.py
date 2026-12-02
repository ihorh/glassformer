from typing import TYPE_CHECKING, Final, get_args

import pytest
import torch

from glassformer.config import TASK_NAMES, TaskName, TaskParams
from glassformer.task import SampleBatch, Task, get_task

if TYPE_CHECKING:
    from collections.abc import Mapping

TASK_PARAMS: Final[Mapping[TaskName, TaskParams]] = {
    "reversal": TaskParams(name="reversal", vocab_size=11, seq_len=16),
    "induction": TaskParams(name="induction", vocab_size=100, seq_len=80),
}


def test_task_names_list_correct():
    assert TASK_NAMES
    assert sorted(TASK_NAMES) == sorted(get_args(TaskName.__value__))
    assert sorted(TASK_NAMES) == sorted(TASK_PARAMS)


SEED: Final = 19


@pytest.mark.default_generator(seed=SEED)
class TestAnyTaskSampleBatchIsCorrect:
    @pytest.fixture
    def task(self, task_params: TaskParams) -> Task:
        return get_task(task_params)

    @pytest.mark.parametrize("batch_size", [1, 7, 128])
    @pytest.mark.parametrize(
        "task_params",
        list(map(TASK_PARAMS.get, TASK_NAMES)),
        ids=TASK_NAMES,
    )
    def test_task_produces_correct_batch(
        self,
        task_params: TaskParams,
        batch_size: int,
        task_batch: SampleBatch,
    ):
        valid, error_msg = task_batch.is_valid_shape_and_dtypes((batch_size, task_params.seq_len))
        assert valid, error_msg

    @pytest.mark.parametrize("task_params", list(map(TASK_PARAMS.get, TASK_NAMES)), ids=TASK_NAMES)
    def test_same_seed_gives_same_batch(self, task_params: TaskParams):
        task = get_task(task_params)
        batch_a = task.sample_batch(8, torch.Generator().manual_seed(SEED))
        batch_b = task.sample_batch(8, torch.Generator().manual_seed(SEED))
        assert torch.equal(batch_a.tokens, batch_b.tokens)
        assert torch.equal(batch_a.targets, batch_b.targets)
        assert torch.equal(batch_a.loss_mask, batch_b.loss_mask)
