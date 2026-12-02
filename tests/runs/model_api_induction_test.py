import logging
import string
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pytest

from glassformer.model import Transformer
from glassformer.model_api import InductionTransformerApi
from glassformer.task import InductionTask

if TYPE_CHECKING:
    from glassformer.config import TaskParams

log = logging.getLogger(__name__)

DIR: Final = Path("runs") / "induction-2l"


@pytest.fixture
def api() -> InductionTransformerApi:
    return InductionTransformerApi(Transformer.load_transformer_from_dir(DIR))


@pytest.fixture
def task_params(api: InductionTransformerApi) -> TaskParams:
    return api._task.task_params  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001


@pytest.fixture
def prompt(task_params: TaskParams, prefix: str, segment: str, *, strict: bool) -> str:
    seg_len = len(segment)
    if strict:
        assert InductionTask.SEG_LEN_MIN <= seg_len <= InductionTask.SEG_LEN_MAX
        assert len(prefix) <= task_params.seq_len - 2 * seg_len
    assert len(set(segment)) == seg_len, "segment tokens must be distinct"
    assert all(letter_to_num[ch] < task_params.vocab_size for ch in prefix + segment)
    return prefix + segment + segment[0]


letter_to_num = {char: idx for idx, char in enumerate(string.ascii_letters)}
num_to_letter = {v: k for k, v in letter_to_num.items()}


@pytest.mark.parametrize(
    ("expected", "prefix", "segment", "strict"),
    [
        ("zxcvAsdfAsdfAsdfAsdfAsdfAsdfAsdfAsdfAsdfAsdfAsdf", "zxcv", "Asdf", True),
        ("QwerQwerQwerQwerQwerQwerQwerQwerQwerQwerQwerQwer", "", "Qwer", True),
        ("ilovenyilovenyilovenyilovenyilovenyilovenyiloven", "", "iloveny", True),
        ("xyabcabcabcabcabcabcabcabcabcabcabcabcabcabcabca", "xy", "abc", False),  # L = 3, below the training min of 4
        (None, "", "abcdefghijklmnopqrst", False),  # L = 20, beyond the training max of 16
    ],
)
def test_model_api_induction_complete(api: InductionTransformerApi, prompt: str, expected: str | None):
    tokens = [letter_to_num[ch] for ch in prompt]
    result = api.complete(tokens)
    letters = "".join([num_to_letter[n] for n in result])
    if expected is not None:
        assert letters == expected
    log.info("induction test case - %s\ninput    : %s\nresult.  : %s\nexpected : %s", prompt, prompt, letters, expected)
