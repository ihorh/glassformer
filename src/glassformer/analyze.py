import csv
from pathlib import Path  # noqa: TC003
from typing import TYPE_CHECKING

import torch
from pydantic_settings import BaseSettings, CliPositionalArg

from glassformer.model import Transformer, TransformerOutput
from glassformer.task import InductionTask, get_task

if TYPE_CHECKING:
    from collections.abc import Mapping

    from torch import Generator

    from glassformer.task import SampleBatch, Task


class AnalyzeCmd(BaseSettings):
    model_dir: CliPositionalArg[Path]

    def cli_cmd(self) -> None:
        analyze(self.model_dir, self.model_dir)


def analyze(model_dir: Path, out_dir: Path) -> None:
    transformer = Transformer.load_transformer_from_dir(model_dir)
    task = get_task(transformer.task_params)
    n_samples = 128
    generator = torch.Generator().manual_seed(42)
    group_patterns_map: Mapping[str, tuple[torch.Tensor, ...]] = {}
    for group, batch in analysis_batches(task, n_samples, generator).items():
        with torch.no_grad():
            out: TransformerOutput = transformer(batch.tokens)
        group_patterns_map[group] = out.patterns
    write_attention_csv(group_patterns_map, out_dir / "attention.csv")


def analysis_batches(task: Task, batch_size: int, generator: Generator) -> dict[str, SampleBatch]:
    """Return the batches to analyze, keyed by the group each one plots in.

    Each group's patterns are averaged, so the rows of one batch must put
    the same structure at the same positions. Induction rows therefore share
    a segment length and a prefix length; other tasks get one group, all.
    """
    match task:
        case InductionTask():
            return {
                "L=4": task.sample_batch(batch_size, generator, fixed_prefix_length=0, fixed_segment_length=4),
                "L=8": task.sample_batch(batch_size, generator, fixed_prefix_length=0, fixed_segment_length=8),
                "L=16": task.sample_batch(batch_size, generator, fixed_prefix_length=0, fixed_segment_length=16),
                "L=16,p=16": task.sample_batch(batch_size, generator, fixed_prefix_length=16, fixed_segment_length=16),
            }
        case _:
            return {"all": task.sample_batch(batch_size, generator)}


def write_attention_csv(group_patterns_map: Mapping[str, tuple[torch.Tensor, ...]], path: Path) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "layer", "head", "query", "key", "weight"])
        for group, patterns in group_patterns_map.items():
            for layer, pattern in enumerate(patterns):
                mean = pattern.mean(dim=0)  # (head, query, key)
                n_heads, seq_len, _ = mean.shape
                for head in range(n_heads):
                    for query in range(seq_len):
                        for key in range(query + 1):
                            writer.writerow([group, layer, head, query, key, round(mean[head, query, key].item(), 4)])
