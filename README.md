# glassformer

glassformer will be a small decoder-only transformer in plain PyTorch, small
enough to train on a laptop CPU in minutes. It learns three synthetic tasks:
reversing a sequence, continuing a repeated sequence by copying from earlier in
the input, and adding numbers modulo a prime. For each task, the way the model
should solve it is known in advance, as an anti-diagonal attention map is for
reversal. Tests can then check that solution in the weights, not only in the
loss.

Reversal and induction work so far. Modular addition is still to come.

The training curves and attention patterns of the committed runs are charted
at <https://ihorh.github.io/glassformer/>. CI rebuilds that page on every push
to `main`.

The explainer app at <https://glassformer.streamlit.app> walks through the
model and what it learns as a short book. Its source is in `apps/streamlit/`.

## Development

You need [uv](https://docs.astral.sh/uv/). It installs the Python version
pinned in `.python-version` when you sync.

```sh
uv sync
uv run pytest
uv run pyright
uvx ruff check
uvx ruff format --check
uvx rumdl check .
```

Ruff and rumdl run through `uvx`, so neither is a project dependency.

Prose wraps at 80 columns: Markdown, plain text, comments, and docstrings.
Code wraps at 120. Ruff checks comments and docstrings, and rumdl checks
Markdown. CI runs these checks on every push to `main` and on every pull
request, and also checks the width of `LICENSE` and any `.txt` file.

To run the explainer app on your machine:

```sh
uv run streamlit run apps/streamlit/main.py
```

Streamlit opens the app in your browser and prints its local address.

## License

Copyright © 2026 Ihor H.

The glassformer mark, in any file that holds it, and the social preview are
under no open license. All rights to them are reserved. The rest of the
repository is under two open licenses.

The text and the diagrams are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see
[LICENSE-CC-BY-4.0.txt](LICENSE-CC-BY-4.0.txt). Everything else, the code
included, is under the MIT License; see [LICENSE](LICENSE).

The text and the diagrams are:

- the Markdown documentation;
- the diagrams in `docs/`;
- the article text that the explainer app in `apps/streamlit/` shows, even
  where it sits in a Python file.

Code is under MIT wherever it sits. That includes comments, docstrings, and the
code samples that the docs and the app show. To credit the text, name Ihor H.
and link to this repository.
