from typing import TYPE_CHECKING, cast

import torch

from glassformer.task import InductionTask, ReversalTask

if TYPE_CHECKING:
    from collections.abc import Sequence

    from glassformer.model import Transformer, TransformerOutput


class ReversalTransformerApi:
    def __init__(self, transformer: Transformer) -> None:
        self._task = ReversalTask(transformer.task_params)
        self._transformer = transformer

    def reverse(self, inp: Sequence[int]) -> Sequence[int]:
        self._require_valid_input(inp)
        tokens = torch.tensor([[*inp, ReversalTask.SEP_TOKEN]])
        with torch.no_grad():
            for _ in range(ReversalTask.INP_SEQ_LEN):
                out: TransformerOutput = self._transformer(tokens)
                next_token = out.logits[:, -1].argmax(-1, keepdim=True)
                tokens = torch.cat((tokens, next_token), dim=1)
        result = cast("Sequence[int]", tokens[0].tolist())  # pyright: ignore[reportUnknownMemberType]
        return result[ReversalTask.INP_SEQ_LEN + 1 :]

    @classmethod
    def _require_valid_input(cls, inp: Sequence[int]) -> None:
        if not cls.validate_input(inp):
            msg = f"expected {ReversalTask.INP_SEQ_LEN} digits from 0 to 9, got {list(inp)}"
            raise ValueError(msg)

    @staticmethod
    def validate_input(inp: Sequence[int]) -> bool:
        return len(inp) == ReversalTask.INP_SEQ_LEN and all(0 <= x < 10 for x in inp)  # noqa: PLR2004


class InductionTransformerApi:
    def __init__(self, transformer: Transformer) -> None:
        self._task = InductionTask(transformer.task_params)
        self._transformer = transformer

    def complete(self, prompt: Sequence[int], n_tokens: int | None = None) -> Sequence[int]:
        n_tokens = n_tokens or (self._transformer.task_params.seq_len - len(prompt))
        tokens = torch.tensor([list(prompt)])
        with torch.no_grad():
            for _ in range(n_tokens):
                out: TransformerOutput = self._transformer(tokens)
                next_token = out.logits[:, -1].argmax(-1, keepdim=True)
                tokens = torch.cat((tokens, next_token), dim=1)
        return tokens[0, :].tolist()  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
