import tomllib
from typing import TYPE_CHECKING, Self, cast

import torch

from glassformer.config import ModelParams, TaskParams
from glassformer.model import ModelConfig, Transformer
from glassformer.tasks import reversal

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


class ReversalTransformerApi:
    def __init__(self, transformer: Transformer) -> None:
        self._transformer = transformer

    def reverse(self, inp: Sequence[int]) -> Sequence[int]:
        self._require_valid_input(inp)
        tokens = torch.tensor([[*inp, reversal.SEP_TOKEN]])
        with torch.no_grad():
            for _ in range(reversal.INP_SEQ_LEN):
                next_token = self._transformer(tokens).logits[:, -1].argmax(-1, keepdim=True)
                tokens = torch.cat((tokens, next_token), dim=1)
        result = cast("Sequence[int]", tokens[0].tolist())  # pyright: ignore[reportUnknownMemberType]
        return result[reversal.INP_SEQ_LEN + 1 :]

    @classmethod
    def _require_valid_input(cls, inp: Sequence[int]) -> None:
        if not cls.validate_input(inp):
            msg = f"expected {reversal.INP_SEQ_LEN} digits from 0 to 9, got {list(inp)}"
            raise ValueError(msg)

    @staticmethod
    def validate_input(inp: Sequence[int]) -> bool:
        return len(inp) == reversal.INP_SEQ_LEN and all(0 <= x < 10 for x in inp)  # noqa: PLR2004

    @classmethod
    def create_api_from_dir(cls, path: Path) -> Self:
        return cls(cls.load_transformer_from_dir(path))

    @staticmethod
    def load_transformer_from_dir(path: Path) -> Transformer:
        config = tomllib.loads((path / "config.toml").read_text())
        task_params = TaskParams.model_validate(config["task_params"])
        reversal.check_params(task_params)
        model_params = ModelParams.model_validate(config["model"])
        model_config = ModelConfig.from_config_params(task_params, model_params)
        transformer = Transformer(model_config)
        transformer.load_state_dict(torch.load(path / "model.pt", weights_only=True))
        transformer.eval()
        return transformer
