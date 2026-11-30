from typing import TYPE_CHECKING, cast

from pydantic_settings import (
    BaseSettings,
    CliPositionalArg,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    TomlConfigSettingsSource,
)

if TYPE_CHECKING:
    from collections.abc import Mapping


class TomlSettingsFromPositionalArg(BaseSettings):
    params_file: CliPositionalArg[str]

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,  # noqa: ARG003
        dotenv_settings: PydanticBaseSettingsSource,  # noqa: ARG003
        file_secret_settings: PydanticBaseSettingsSource,  # noqa: ARG003
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        init_kwargs: Mapping[str, str] = cast(
            "Mapping[str, str]",
            cast("InitSettingsSource", init_settings).init_kwargs,  # pyright: ignore[reportUnknownMemberType]
        )
        flags = init_kwargs.keys() - {"params_file"}
        if flags:
            msg = f"set {', '.join(sorted(flags))} in the params file, not on the command line"
            raise ValueError(msg)
        return (init_settings, TomlConfigSettingsSource(settings_cls, init_kwargs["params_file"]))
