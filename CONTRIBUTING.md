# Contributing

## Checks

CI runs these, so run them before you push:

```sh
uv sync --locked
uvx ruff check
uvx ruff format --check
uvx rumdl check .
uv run pyright
uv run pytest
```

Ruff, pyright, and rumdl are configured in `pyproject.toml`. Fix what they
report instead of silencing it.

## Code

- Docstrings use the numpy format (`Parameters`, `Returns`, `Examples`).
- Comments and docstrings wrap at 80 columns. Code wraps at 120.
