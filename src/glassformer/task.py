import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, Literal, NamedTuple, Protocol

import torch
from torch import Generator, Tensor

if TYPE_CHECKING:
    from glassformer.config import TaskParams

log = logging.getLogger(__name__)


def get_task(task_params: TaskParams, to_device: Literal["cpu", "mps"] | None = None) -> Task:
    match task_params.name:
        case "reversal":
            return ReversalTask(task_params, to_device)
        case "induction":
            return InductionTask(task_params, to_device)


type _size = torch.Size | list[int] | tuple[int, ...]  # noqa: PYI042


class SampleBatch(NamedTuple):
    tokens: Tensor
    targets: Tensor
    loss_mask: Tensor

    def to(self, device: Literal["cpu", "mps"] | None) -> SampleBatch:
        return SampleBatch._make(t.to(device) for t in self) if device else self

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
    to_device: Literal["cpu", "mps"] | None = None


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
        return SampleBatch(tokens, targets, masks).to(self.to_device)

    @classmethod
    def _check_params(cls, task_params: TaskParams) -> None:
        if task_params.vocab_size != cls.VOCAB_SIZE:
            msg = f"reversal needs vocab_size={cls.VOCAB_SIZE}, got {task_params.vocab_size}"
            raise ValueError(msg)
        if task_params.seq_len != cls.SEQ_LEN:
            msg = f"reversal needs seq_len={cls.SEQ_LEN}, got {task_params.seq_len}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class InductionTask(BaseTask):
    SEG_LEN_MIN: ClassVar[Final] = 4
    SEG_LEN_MAX: ClassVar[Final] = 16

    def __post_init__(self) -> None:
        self._check_params(self.task_params)

    def sample_batch(
        self,
        batch_size: int,
        generator: Generator,
        *,
        fixed_prefix_length: int | None = None,
        fixed_segment_length: int | None = None,
    ) -> SampleBatch:
        """Return (tokens, targets, loss_mask), each of shape (batch, seq_len).

        Each row is random noise, a segment of distinct tokens, the same
        segment again, and more noise. Segment and prefix lengths vary per row.
        The mask selects the targets in the second copy, except its first
        token, which nothing predicts.
        """

        def randint_per_row(high: Tensor, generator: Generator) -> Tensor:
            """Draw one integer in [0, high) per row. High's shape (rows, 1)."""
            return (torch.rand(high.shape, generator=generator) * high).long()

        segm_len_min = self.SEG_LEN_MIN
        segm_len_max = self.SEG_LEN_MAX
        seq_len = self.task_params.seq_len
        vocab_size = self.task_params.vocab_size

        if fixed_segment_length is not None:
            segm_len = torch.full((batch_size, 1), fixed_segment_length)
        else:
            segm_len = torch.randint(segm_len_min, segm_len_max + 1, (batch_size, 1), generator=generator)

        if fixed_prefix_length is not None:
            prefix_len = torch.full((batch_size, 1), fixed_prefix_length)
        else:
            prefix_len = randint_per_row(seq_len - 2 * segm_len + 1, generator)

        ws_ones = torch.ones(batch_size, vocab_size)
        segments = torch.multinomial(ws_ones, segm_len_max, replacement=False, generator=generator)
        noise = torch.randint(0, vocab_size, (batch_size, seq_len + 1), generator=generator)

        # Each cell's distance from the start of its row's first copy,
        # (batch, SEQ_LEN + 1).
        offset = torch.arange(seq_len + 1) - prefix_len
        in_copies = (offset >= 0) & (offset < 2 * segm_len)
        seq = torch.where(in_copies, segments.gather(1, offset % segm_len), noise)

        query_offset = offset[:, :-1]
        loss_mask = (query_offset >= segm_len) & (query_offset < 2 * segm_len - 1)
        return SampleBatch(seq[:, :-1], seq[:, 1:], loss_mask).to(self.to_device)

    @classmethod
    def _check_params(cls, task_params: TaskParams) -> None:
        if task_params.seq_len < 2 * cls.SEG_LEN_MAX:
            msg = f"induction needs seq_len >= {2 * cls.SEG_LEN_MAX}, got {task_params.seq_len}"
            raise ValueError(msg)
        if task_params.vocab_size < cls.SEG_LEN_MAX:
            msg = f"induction needs vocab_size >= {cls.SEG_LEN_MAX}, got {task_params.vocab_size}"
            raise ValueError(msg)
