import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch

from glassformer.model import ModelConfig, Transformer, TransformerOutput
from glassformer.tasks import reversal

if TYPE_CHECKING:
    from pathlib import Path

    from glassformer.config import ModelParams, TrainParams

log = logging.getLogger(__name__)


def train(
    seed: int,
    model_params: ModelParams,
    train_params: TrainParams,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_config = ModelConfig(
        vocab_size=reversal.VOCAB_SIZE,
        seq_len=reversal.SEQ_LEN,
        n_layers=model_params.n_layers,
        n_heads=model_params.n_heads,
        d_model=model_params.d_model,
        d_mlp=model_params.d_mlp,
        use_mlp=model_params.use_mlp,
        use_layernorm=model_params.use_layernorm,
    )

    batch_size = train_params.batch_size
    steps = train_params.steps
    eval_every = train_params.eval_every
    dense_eval_every = max(eval_every // 10, 1)

    generator = torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]

    transformer = Transformer(model_config)

    optimizer = torch.optim.AdamW(
        transformer.parameters(),
        lr=train_params.lr,
        weight_decay=train_params.weight_decay,
    )

    loss = torch.tensor(float("inf"))

    eval_batch = reversal.sample_batch(1024, torch.Generator().manual_seed(seed + 1))

    eval_result = _eval_transformer(transformer, eval_batch)
    log.info("EVAL. Initial seq accuracy: %.3f%%", eval_result.accuracy_sequence * 100)
    log.info("EVAL. Initial dig accuracy: %.3f%%", eval_result.accuracy_digit * 100)

    transformer.train()

    for i in range(steps):
        tokens, targets, loss_mask = reversal.sample_batch(batch_size, generator)
        result: TransformerOutput = transformer(tokens)
        logits = result.logits
        loss = torch.nn.functional.cross_entropy(logits[loss_mask], targets[loss_mask])
        optimizer.zero_grad()
        loss.backward()  # pyright: ignore[reportUnknownMemberType]
        optimizer.step()  # pyright: ignore[reportUnknownMemberType]

        if i % eval_every == 0 or (i < eval_every and i % dense_eval_every == 0):
            eval_result = _eval_transformer(transformer, eval_batch)
            log.info("EVAL. step %d seq acc: %.3f%%", i, eval_result.accuracy_sequence * 100)
            log.info("EVAL. step %d dig acc: %.3f%%", i, eval_result.accuracy_digit * 100)
            log.info("LOSS. step %d loss: %.5f", i, loss.item())

            transformer.train()

    eval_result = _eval_transformer(transformer, eval_batch)
    log.info("EVAL. Final seq acc: %.3f%%", eval_result.accuracy_sequence * 100)
    log.info("EVAL. Final dig acc: %.3f%%", eval_result.accuracy_digit * 100)
    log.info("EVAL LOSS. final: %.5f", eval_result.loss)
    log.info("LOSS. final: %.5f", loss.item())

    torch.save(transformer.state_dict(), out_dir / "model.pt")


@dataclass(frozen=True, slots=True, kw_only=True)
class EvalResult:
    loss: torch.Tensor
    accuracy_digit: float
    accuracy_sequence: float


def _eval_transformer(
    transformer: Transformer,
    eval_batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> EvalResult:
    eval_tokens, eval_targets, eval_mask = eval_batch
    transformer.eval()
    with torch.no_grad():
        eval_logits = cast("TransformerOutput", transformer(eval_tokens)).logits
        eval_loss = torch.nn.functional.cross_entropy(eval_logits[eval_mask], eval_targets[eval_mask])
        correct = (eval_logits.argmax(-1) == eval_targets) | ~eval_mask
        seq_accuracy = correct.all(dim=1).float().mean()
        eval_accuracy = (eval_logits.argmax(-1) == eval_targets)[eval_mask].float().mean()

    return EvalResult(
        loss=eval_loss,
        accuracy_digit=eval_accuracy.item(),
        accuracy_sequence=seq_accuracy.item(),
    )
