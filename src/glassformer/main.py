import logging
import logging.config
import os
import tomllib
from pathlib import Path

from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliSubCommand,
)

from glassformer.analyze import AnalyzeCmd  # noqa: TC001
from glassformer.train import TrainCmd  # noqa: TC001


class GlassFormerApp(BaseSettings):
    train: CliSubCommand[TrainCmd]
    analyze: CliSubCommand[AnalyzeCmd]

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
