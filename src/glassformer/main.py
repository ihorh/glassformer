from pathlib import Path
from typing import Final

from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliSubCommand,
)

from glassformer._settings import TomlSettingsFromPositionalArg
from glassformer.config import ModelParams, TrainParams  # noqa: TC001
from glassformer.model import ModelConfig
from glassformer.tasks import reversal

OUT: Final[Path] = Path.cwd() / "runs" / "reversal"


def _train(model_config: ModelConfig, out_file: Path) -> None:
    with out_file.open("w") as stream:
        print(model_config, file=stream)


class TrainCmd(TomlSettingsFromPositionalArg):
    seed: int
    model: ModelParams
    train: TrainParams

    def cli_cmd(self) -> None:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        model_config = ModelConfig(
            vocab_size=reversal.VOCAB_SIZE,
            seq_len=reversal.SEQ_LEN,
            n_layers=self.model.n_layers,
            n_heads=self.model.n_heads,
            d_model=self.model.d_model,
            d_mlp=self.model.d_mlp,
            use_mlp=self.model.use_mlp,
            use_layernorm=self.model.use_layernorm,
        )
        _train(model_config, OUT)


class GlassFormerApp(BaseSettings):
    train: CliSubCommand[TrainCmd]

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


def main() -> None:
    CliApp.run(GlassFormerApp)
