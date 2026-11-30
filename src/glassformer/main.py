from pathlib import Path
from typing import Final

from pydantic_settings import (
    BaseSettings,
    CliApp,
    CliSubCommand,
)

from glassformer._settings import TomlSettingsFromPositionalArg

OUT: Final[Path] = Path.cwd() / "runs" / "reversal"


class TrainCmd(TomlSettingsFromPositionalArg):
    asdf: str

    def cli_cmd(self) -> None:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        with OUT.open("w") as stream:
            print("hwd", file=stream)


class GlassFormerApp(BaseSettings):
    train: CliSubCommand[TrainCmd]

    def cli_cmd(self) -> None:
        CliApp.run_subcommand(self)


def main() -> None:
    CliApp.run(GlassFormerApp)
