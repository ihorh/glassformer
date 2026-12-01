import logging
import logging.config
import os
import shutil
import tomllib
from pathlib import Path

from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliPositionalArg,
    CliSubCommand,
)

from glassformer.config import ModelTrainConfig
from glassformer.train import train


class TrainCmd(BaseSettings):
    params_file: CliPositionalArg[Path]
    out_dir: CliPositionalArg[Path]

    def cli_cmd(self) -> None:
        config = ModelTrainConfig.model_validate_toml(self.params_file.read_text())
        self.out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.params_file, self.out_dir / "config.toml")
        train(config, self.out_dir)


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
