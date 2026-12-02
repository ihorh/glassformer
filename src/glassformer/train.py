import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path  # noqa: TC003
from typing import Literal, TypedDict, cast

import torch
from pydantic_settings import BaseSettings, CliPositionalArg, SettingsConfigDict

from glassformer.config import ModelTrainConfig
from glassformer.model import Transformer, TransformerOutput
from glassformer.task import get_task

log = logging.getLogger(__name__)


class TrainCmd(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GLASSFORMER_")

    params_file: CliPositionalArg[Path]
    out_dir: CliPositionalArg[Path]
    device: Literal["cpu", "mps"] = "cpu"

    def cli_cmd(self) -> None:
        if self.device == "mps" and not torch.backends.mps.is_available():
            msg = "--device mps needs Apple silicon with an MPS-enabled torch build"
            raise SystemExit(msg)
        config = ModelTrainConfig.model_validate_toml(self.params_file.read_text())
        self.out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.params_file, self.out_dir / "config.toml")
        train(config, self.out_dir, self.device)


def train(config: ModelTrainConfig, out_dir: Path, device: Literal["cpu", "mps"]) -> None:
    task_params = config.task_params
    model_params = config.model_params
    train_params = config.train_params

    task = get_task(task_params, device)

    batch_size = train_params.batch_size
    steps = train_params.steps
    eval_every = train_params.eval_every
    dense_eval_every = max(eval_every // 10, 1)

    generator = torch.manual_seed(train_params.seed)  # pyright: ignore[reportUnknownMemberType]

    transformer = Transformer(task_params, model_params).to(device)

    optimizer = torch.optim.AdamW(
        transformer.parameters(),
        lr=train_params.lr,
        weight_decay=train_params.weight_decay,
    )

    eval_batch = task.sample_batch(1024, torch.Generator().manual_seed(train_params.seed + 1))

    log.info("model on %s, batch on %s", next(transformer.parameters()).device, eval_batch.tokens.device)

    eval_result = _eval_transformer(transformer, eval_batch)
    jsonline = _metrics_record_line(0, None, eval_result)
    log.info(_record_line_to_str(jsonline))

    transformer.train()

    with (out_dir / "metrics.jsonl").open("w") as stream:
        print(json.dumps(jsonline), file=stream)

        for i in range(1, steps + 1):
            tokens, targets, loss_mask = task.sample_batch(batch_size, generator)
            result: TransformerOutput = transformer(tokens)
            logits = result.logits
            loss = torch.nn.functional.cross_entropy(logits[loss_mask], targets[loss_mask])
            optimizer.zero_grad()
            loss.backward()  # pyright: ignore[reportUnknownMemberType]
            optimizer.step()  # pyright: ignore[reportUnknownMemberType]

            if i == steps or i % eval_every == 0 or (i < eval_every and i % dense_eval_every == 0):
                eval_result = _eval_transformer(transformer, eval_batch)
                jsonline = _metrics_record_line(i, loss.item(), eval_result)
                log.info(_record_line_to_str(jsonline))
                print(json.dumps(jsonline), file=stream)

                transformer.train()

    (out_dir / "summary.json").write_text(json.dumps(jsonline, indent=2) + "\n")
    torch.save({k: v.cpu() for k, v in transformer.state_dict().items()}, out_dir / "model.pt")


class MetricsRecordLine(TypedDict):
    step: int
    train_loss: float | None
    eval_loss: float
    acc_dig: float
    acc_seq: float


def _metrics_record_line(step: int, train_loss: float | None, eval_result: EvalResult) -> MetricsRecordLine:
    return MetricsRecordLine(
        step=step,
        train_loss=train_loss,
        eval_loss=eval_result.loss,
        acc_dig=eval_result.accuracy_digit,
        acc_seq=eval_result.accuracy_sequence,
    )


def _record_line_to_str(r: MetricsRecordLine) -> str:
    train_loss = "-" if r["train_loss"] is None else f"{r['train_loss']:.5f}"
    return (
        f"#{r['step']} - loss: {train_loss}, evloss: {r['eval_loss']:.5f}, "
        f"accdig: {r['acc_dig']:.3%}, accseq: {r['acc_seq']:.3%}"
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class EvalResult:
    loss: float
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
        loss=eval_loss.item(),
        accuracy_digit=eval_accuracy.item(),
        accuracy_sequence=seq_accuracy.item(),
    )
