import logging
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pytest

from glassformer.model import Transformer
from glassformer.model_api import ReversalTransformerApi

if TYPE_CHECKING:
    from collections.abc import Sequence

log = logging.getLogger(__name__)

DIR: Final = Path("runs") / "reversal"


@pytest.fixture
def api() -> ReversalTransformerApi:
    return ReversalTransformerApi(Transformer.load_transformer_from_dir(DIR))


@pytest.mark.parametrize(
    "inp",
    [
        [1, 2, 3, 4, 5, 5, 7, 8],
        [2, 0, 2, 6, 1, 1, 3, 0],
    ],
)
def test_model_api_reversal(api: ReversalTransformerApi, inp: Sequence[int]):
    assert list(reversed(inp)) == api.reverse(inp)
