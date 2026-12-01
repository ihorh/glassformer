from pathlib import Path

import torch
from pydantic_settings import BaseSettings, CliPositionalArg

from glassformer.model import Transformer, TransformerOutput
from glassformer.task import ReversalTask


class AnalyzeCmd(BaseSettings):
    model_dir: CliPositionalArg[str]

    def cli_cmd(self) -> None:
        print("hello world!")  # noqa: T201
        transformer = Transformer.load_transformer_from_dir(Path(self.model_dir))
        tensor = mean_pattern(transformer, 128, torch.Generator())
        torch.set_printoptions(precision=2, sci_mode=False, linewidth=200)  # pyright: ignore[reportUnknownMemberType]
        print(tensor)  # noqa: T201


def mean_pattern(transformer: Transformer, n_samples: int, generator: torch.Generator) -> torch.Tensor:
    task = ReversalTask(transformer.task_params)
    tokens, _, _ = task.sample_batch(n_samples, generator)
    with torch.no_grad():
        out: TransformerOutput = transformer(tokens)
    patterns = out.patterns
    return patterns[0][:, 0].mean(dim=0)
