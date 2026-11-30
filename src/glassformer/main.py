import logging
import logging.config
import os
import shutil
import tomllib
from pathlib import Path
from typing import Final

from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliSubCommand,
)

from glassformer._settings import TomlSettingsFromPositionalArg
from glassformer.config import ModelParams, TaskParams, TrainParams  # noqa: TC001
from glassformer.train import train

OUT: Final[Path] = Path.cwd() / "runs" / "reversal"


class TrainCmd(TomlSettingsFromPositionalArg):
    seed: int
    task_params: TaskParams
    model: ModelParams
    train: TrainParams

    def cli_cmd(self) -> None:
        OUT.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.params_file, OUT / "config.toml")

        train(self.seed, self.task_params, self.model, self.train, OUT)


class GlassFormerApp(BaseSettings):
    train: CliSubCommand[TrainCmd]

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


def setup_logging(config_path: str = "logging.toml") -> None:
    path = Path(config_path)
    if path.exists():
        with path.open("rb") as f:
            config = tomllib.load(f)
        logging.config.dictConfig(config)
    else:
        msg = "logging not configured"
        raise RuntimeError(msg)


def main() -> None:
    logging_config_file = os.getenv("PYTHON_LOGGING_CONFIG_FILE", "config/logging.toml")
    setup_logging(logging_config_file)
    CliApp.run(GlassFormerApp)
