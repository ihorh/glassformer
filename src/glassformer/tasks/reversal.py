from typing import Final

import torch
from torch import Tensor

VOCAB_SIZE: Final = 11
INP_SEQ_LEN: Final = 8
SEQ_LEN: Final = 2 * INP_SEQ_LEN  # x0..x7 SEP y0..y6
SEP_TOKEN: Final = 10


def sample_batch(batch_size: int, generator: torch.Generator) -> tuple[Tensor, Tensor, Tensor]:
    """Return (tokens, targets, loss_mask), each of shape (batch, 16)."""
    xs = torch.randint(0, 10, (batch_size, INP_SEQ_LEN), generator=generator)
    ys = torch.flip(xs, dims=[1])
    ss = torch.cat((xs, torch.full((batch_size, 1), SEP_TOKEN), ys), dim=1)
    tokens = ss[:, 0:(SEQ_LEN)]
    targets = ss[:, 1 : SEQ_LEN + 1]
    masks = torch.zeros((batch_size, SEQ_LEN), dtype=torch.bool)
    masks[:, INP_SEQ_LEN:] = True
    return (tokens, targets, masks)
