import logging
from io import StringIO
from typing import Final

import pytest
import torch

from glassformer.config import ModelConfig, ModelParams, TaskParams
from glassformer.model import Transformer, TransformerOutput

log = logging.getLogger(__name__)

MANUAL_SEED: Final = 42
VOCAB_SIZE: Final = 15
SEQ_LEN: Final = 10
BATCH_SIZE: Final = 3


@pytest.fixture(autouse=True)
def generator() -> torch.Generator:
    """Set manual generator seed globally."""
    return torch.manual_seed(MANUAL_SEED)  # pyright: ignore[reportUnknownMemberType]


@pytest.fixture(scope="module")
def model_config() -> ModelConfig:
    model_config = ModelConfig(
        task_params=TaskParams(
            name="reversal",
            vocab_size=VOCAB_SIZE,
            seq_len=SEQ_LEN,
        ),
        model_params=ModelParams(
            n_layers=2,
            n_heads=2,
            d_model=64,
            d_mlp=128,
            use_mlp=True,
            use_layernorm=True,
        ),
    )
    log.info("model config: %s", model_config)
    log.info("model config - vocab_size: %s", model_config.task_params.vocab_size)
    log.info("model config - seq_len.  : %s", model_config.task_params.seq_len)

    return model_config


@pytest.fixture
def transformer(model_config: ModelConfig) -> Transformer:
    return Transformer(model_config.task_params, model_config.model_params)


@pytest.fixture
def batch(model_config: ModelConfig) -> torch.Tensor:
    task_params = model_config.task_params
    return torch.randint(0, task_params.vocab_size, (BATCH_SIZE, task_params.seq_len))


@pytest.mark.parametrize("edit_idx", [5, 7])
def test_model_causality(transformer: Transformer, batch: torch.Tensor, edit_idx: int):
    """The logits at position `i` depend only on tokens `0` through `i`.

    If this ever broke, the model could peek at the token it's supposed to
    predict, and training would look perfect while the model learned nothing.
    """
    log.info("batch shape: %s", batch.shape)
    log.info("change at position: %s", edit_idx)

    batch_clone = batch.clone()
    log.info("before: batch_clone[0, %d]=%d", edit_idx, batch_clone[0, edit_idx])

    batch_clone[0, edit_idx] = (batch_clone[0, edit_idx] + 5) % VOCAB_SIZE
    log.info("after : batch_clone[0, %d]=%d", edit_idx, batch_clone[0, edit_idx])

    out: TransformerOutput = transformer(batch)
    out_clone: TransformerOutput = transformer(batch_clone)

    assert torch.equal(out.logits[:, :edit_idx], out_clone.logits[:, :edit_idx])
    assert not torch.equal(out.logits[:, edit_idx:], out_clone.logits[:, edit_idx:])


def test_model_attention_patterns(transformer: Transformer, batch: torch.Tensor):
    """Each row of every pattern is a prob distribution over earlier positions.

    So following must be true:
    - Each row sums to 1
    - Everything above the diagonal is exactly 0
    """
    out: TransformerOutput = transformer(batch)
    for p in out.patterns:
        torch.testing.assert_close(p.sum(dim=-1), torch.ones(p.shape[:-1]))
        assert torch.equal(p.triu(diagonal=1), torch.zeros_like(p))


OVERFIT_BATCH_SIZE: Final = 8
OVERFIT_STEPS: Final = 300
OVERFIT_MAX_LOSS: Final = 0.05


def test_model_can_overfit(model_config: ModelConfig):
    """Gradients reach every part of the model.

    So it can memorize a small fixed batch. If a wiring bug blocks the gradient
    somewhere, the loss stalls.
    """
    task_params = model_config.task_params
    transformer = Transformer(task_params, model_config.model_params)
    tokens = torch.randint(0, task_params.vocab_size, (OVERFIT_BATCH_SIZE, task_params.seq_len))
    tokens[:, 0] = torch.arange(OVERFIT_BATCH_SIZE)  # give each sequence a different first token
    inputs = tokens[:, :-1]
    targets = tokens[:, 1:]
    optimizer = torch.optim.AdamW(transformer.parameters(), lr=1e-2)

    log.info("targets shape: %s", targets.shape)
    targets = targets.reshape(-1)
    log.info("targets re-shape: %s", targets.shape)

    loss = torch.tensor(float("inf"))

    for i in range(OVERFIT_STEPS):
        logits = transformer(inputs).logits
        logits = logits.reshape(-1, task_params.vocab_size)
        loss = torch.nn.functional.cross_entropy(logits, targets)
        optimizer.zero_grad()
        loss.backward()  # pyright: ignore[reportUnknownMemberType]
        optimizer.step()  # pyright: ignore[reportUnknownMemberType]

        if i % 20 == 0 and log.isEnabledFor(logging.INFO):
            log.info("step %d loss: %.5f", i, loss.item())

    log.info("final loss: %.5f", loss.item())
    assert loss.item() < OVERFIT_MAX_LOSS


def test_model_params(transformer: Transformer):
    log.info("model architecture:\n%s", transformer)

    file = StringIO()
    total = 0
    layers = 0
    for name, param in transformer.named_parameters():
        if param.requires_grad:
            print(f"{name}: {param.numel():,}", file=file)
            total += param.numel()
        layers += 1

    log.info("model params:\n%s", file.getvalue())
    log.info("model params total: %s", f"{total:,}")
    log.info("model layers total: %d", layers)

    assert total <= 70_000  # noqa: PLR2004
    assert layers == 16  # noqa: PLR2004
