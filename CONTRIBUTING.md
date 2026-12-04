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

## Licenses and Disclaimer

The License section of the README decides what falls under which license. The
mark and the social preview are reserved, the prose and the diagrams are under
CC BY 4.0, and everything else, the code included, is under MIT.
These files repeat parts of that, so keep them in step:

- `LICENSE` holds the MIT text and the copyright line.
- `LICENSE-CC-BY-4.0.txt` holds the CC BY 4.0 text.
- The License section of `README.md` holds the copyright line and the list of
  what falls under CC BY 4.0.
- The footer in `apps/streamlit/main.py` repeats the copyright line and the
  licenses, and holds the disclaimer.
- `license` and `license-files` in `pyproject.toml` name only MIT, because the
  wheel ships only the code in `src/`.

When you add or change files, check these:

- New prose or diagrams in a place that the README's list already names, such
  as a new page of the app, need no change. Anywhere else, such as images that
  the app shows, add the place to that list.
- Material from someone else's work keeps its own license. Check that its
  license allows the use, credit the work where it appears, and name it in the
  README's License section.
- When the copyright holder, the year, or a license changes, update each file
  above that mentions it.
