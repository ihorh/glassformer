import csv
from pathlib import Path  # noqa: TC003

import torch
from pydantic_settings import BaseSettings, CliPositionalArg

from glassformer.model import Transformer, TransformerOutput
from glassformer.task import get_task


class AnalyzeCmd(BaseSettings):
    model_dir: CliPositionalArg[Path]

    def cli_cmd(self) -> None:
        analyze(self.model_dir, self.model_dir)


def analyze(model_dir: Path, out_dir: Path) -> None:
    transformer = Transformer.load_transformer_from_dir(model_dir)
    task = get_task(transformer.task_params)
    n_samples = 128
    generator = torch.Generator().manual_seed(42)
    tokens, _, _ = task.sample_batch(n_samples, generator)
    with torch.no_grad():
        out: TransformerOutput = transformer(tokens)
    patterns = out.patterns
    write_attention_csv(patterns, out_dir / "attention.csv")


def write_attention_csv(patterns: tuple[torch.Tensor, ...], path: Path) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["layer", "head", "query", "key", "weight"])
        for layer, pattern in enumerate(patterns):
            mean = pattern.mean(dim=0)  # (head, query, key)
            n_heads, seq_len, _ = mean.shape
            for head in range(n_heads):
                for query in range(seq_len):
                    for key in range(query + 1):
                        writer.writerow([layer, head, query, key, round(mean[head, query, key].item(), 4)])
