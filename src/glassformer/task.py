from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, NamedTuple, Protocol

import torch
from torch import Generator, Tensor

if TYPE_CHECKING:
    from glassformer.config import TaskParams


def get_task(task_params: TaskParams) -> Task:
    match task_params.name:
        case "reversal":
            return ReversalTask(task_params)


type _size = torch.Size | list[int] | tuple[int, ...]  # noqa: PYI042


class SampleBatch(NamedTuple):
    tokens: Tensor
    targets: Tensor
    loss_mask: Tensor

    def is_valid_shape_and_dtypes(self, shape: _size) -> tuple[bool, str]:
        """Validate correct shape and dtypes.

        Roughly equivalent to the following code, but with descriptive error
        messages:

            assert batch.tokens.shape == shape
            assert batch.targets.shape == shape
            assert batch.loss_mask.shape == shape

            assert batch.tokens.dtype == torch.long
            assert batch.targets.dtype == torch.long
            assert batch.loss_mask.dtype == torch.bool

            assert torch.equal(batch.targets[:, :-1], batch.tokens[:, 1:])

        Parameters
        ----------
        shape
            The expected shape of `tokens`, `targets`, and `loss_mask`.

        Returns
        -------
        valid : bool
            Whether every check passed.
        error_msg : str
            Empty when valid. Otherwise one line per failed check.

        Examples
        --------
        >>> valid, msg = batch.is_valid_shape_and_dtypes((batch_size, seq_len))
        >>> assert valid, msg
        """
        tokens, targets, mask = self
        lines: list[str] = []

        if tokens.shape != shape:
            lines.append(f"tokens shape {tuple(tokens.shape)}, want {tuple(shape)}")
        if targets.shape != shape:
            lines.append(f"targets shape {tuple(targets.shape)}, want {tuple(shape)}")
        if mask.shape != shape:
            lines.append(f"mask shape {tuple(mask.shape)}, want {tuple(shape)}")

        if tokens.dtype != torch.long:
            lines.append(f"tokens dtype {tokens.dtype}, want torch.long")
        if targets.dtype != torch.long:
            lines.append(f"targets dtype {targets.dtype}, want torch.long")
        if mask.dtype != torch.bool:
            lines.append(f"mask dtype {mask.dtype}, want torch.bool")

        if not torch.equal(targets[:, :-1], tokens[:, 1:]):
            lines.append("targets are not tokens shifted left by one")

        if lines:
            return False, "\n".join(lines)
        return True, ""


class Task(Protocol):
    def sample_batch(self, batch_size: int, generator: Generator) -> SampleBatch: ...

    @property
    def task_params(self) -> TaskParams: ...


@dataclass(frozen=True, slots=True)
class BaseTask:
    task_params: TaskParams


@dataclass(frozen=True, slots=True)
class ReversalTask(BaseTask):
    VOCAB_SIZE: ClassVar[Final] = 11
    INP_SEQ_LEN: ClassVar[Final] = 8
    SEQ_LEN: ClassVar[Final] = 2 * INP_SEQ_LEN  # x0..x7 SEP y0..y6
    SEP_TOKEN: ClassVar[Final] = 10

    def __post_init__(self) -> None:
        self._check_params(self.task_params)

    def sample_batch(self, batch_size: int, generator: torch.Generator) -> SampleBatch:
        """Return (tokens, targets, loss_mask), each of shape (batch, 16)."""
        xs = torch.randint(0, 10, (batch_size, self.INP_SEQ_LEN), generator=generator)
        ys = torch.flip(xs, dims=[1])
        ss = torch.cat((xs, torch.full((batch_size, 1), self.SEP_TOKEN), ys), dim=1)
        tokens = ss[:, 0 : (self.SEQ_LEN)]
        targets = ss[:, 1 : self.SEQ_LEN + 1]
        masks = torch.zeros((batch_size, self.SEQ_LEN), dtype=torch.bool)
        masks[:, self.INP_SEQ_LEN :] = True
        return SampleBatch(tokens, targets, masks)

    @classmethod
    def _check_params(cls, task_params: TaskParams) -> None:
        if task_params.vocab_size != cls.VOCAB_SIZE:
            msg = f"reversal needs vocab_size={cls.VOCAB_SIZE}, got {task_params.vocab_size}"
            raise ValueError(msg)
        if task_params.seq_len != cls.SEQ_LEN:
            msg = f"reversal needs seq_len={cls.SEQ_LEN}, got {task_params.seq_len}"
            raise ValueError(msg)
