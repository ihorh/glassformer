from typing import TYPE_CHECKING, Final

import altair as alt
import streamlit as st

if TYPE_CHECKING:
    from collections.abc import Sequence

# The cyan ramp from docs/design/README.md, from small weights to large ones on
# light pages. Dark pages reverse it, so a large weight is light.
WEIGHT_RAMP: Final[list[str]] = ["#b8e6f0", "#7fcde0", "#4fb3cc", "#2f98b3", "#1f7f99"]
# The page's ground, for text on the cells with the largest weights.
GROUND_COLORS: Final[dict[str, str]] = {"light": "#ffffff", "dark": "#0d1117"}
# Only cells this large get their weight written on them. They are the darkest
# on light pages and the lightest on dark ones, so text in the ground's color
# stays readable.
LABEL_MIN_WEIGHT: Final[float] = 0.9
CELL_PX: Final[int] = 30
INDEX_AXIS_OFFSET_PX: Final[int] = 18


def labels_axis(labels: Sequence[str], *, title: str | None, with_index: bool) -> alt.Axis:
    """Return an axis that shows `labels[i]` at the ordinal value i.

    With `with_index`, each label gets a second line with i itself.
    """
    label = f"{list(labels)}[datum.value]"
    if with_index:
        label = f"[{label}, '' + datum.value]"
    return alt.Axis(title=title, labelAngle=0, labelExpr=label)


def passes_heatmap(weights: Sequence[Sequence[float]], *, tokens: Sequence[str], with_legend: bool) -> alt.LayerChart:
    """Return a cell per weight, with a row for each pass."""
    passes = [str(k + 1) for k in range(len(weights))]
    row_axis = labels_axis(passes, title="Pass", with_index=False)
    return _heatmap(weights, tokens=tokens, row_axis=row_axis, with_legend=with_legend)


def matrix_heatmap(weights: Sequence[Sequence[float]], *, tokens: Sequence[str], n_passes: int) -> alt.LayerChart:
    """Return a cell per weight of an attention matrix, with a row per position.

    The last `n_passes` rows also carry their pass, on the right.
    """
    row_axis = labels_axis(tokens, title=None, with_index=False)
    n_before = len(tokens) - n_passes
    passes = [""] * n_before + [f"Pass {k + 1}" for k in range(n_passes)]
    extra_axes = [
        # The indices sit left of the tokens, as they sit below the tokens on
        # the x axis. The offset clears the token labels.
        alt.Axis(title="Looking from", orient="left", offset=INDEX_AXIS_OFFSET_PX, labelExpr="datum.value"),
        alt.Axis(title=None, orient="right", labelExpr=f"{passes}[datum.value]"),
    ]
    return _heatmap(weights, tokens=tokens, row_axis=row_axis, with_legend=True, extra_axes=extra_axes)


def _heatmap(
    weights: Sequence[Sequence[float]],
    *,
    tokens: Sequence[str],
    row_axis: alt.Axis,
    with_legend: bool,
    extra_axes: Sequence[alt.Axis] = (),
) -> alt.LayerChart:
    """Return a cell per weight, colored by its size.

    The rows are the last rows of an attention pattern, so each row has one
    more cell than the row above it, and the last row fills every column. The
    cells after the end of a row stay empty. Each of `extra_axes` labels the
    rows once more.
    """
    theme = st.context.theme.type or "dark"
    n_rows, n_columns = len(weights), len(tokens)
    cells = [
        {"row": r, "index": c, "token": tokens[c], "weight": row[c]}
        for r, row in enumerate(weights)
        for c in range(n_columns - n_rows + r + 1)
    ]
    ramp = WEIGHT_RAMP if theme == "light" else WEIGHT_RAMP[::-1]
    base = alt.Chart(alt.Data(values=cells)).encode(
        x=alt.X(
            "index:O",
            axis=labels_axis(tokens, title="Looking at", with_index=True),
            scale=alt.Scale(paddingInner=0.08),
        ),
        y=alt.Y("row:O", axis=row_axis, scale=alt.Scale(paddingInner=0.08)),
    )
    rects = base.mark_rect(cornerRadius=2).encode(
        color=alt.Color(
            "weight:Q",
            scale=alt.Scale(domain=[0, 1], range=ramp),
            legend=alt.Legend(title="Weight") if with_legend else None,
        ),
        tooltip=[
            alt.Tooltip("token:N", title="Looking at"),
            alt.Tooltip("index:O", title="Index"),
            alt.Tooltip("weight:Q", title="Weight", format=".3f"),
        ],
    )
    labels = (
        base.transform_filter(alt.datum.weight >= LABEL_MIN_WEIGHT)
        .mark_text(fontSize=10)
        .encode(
            # The y axes resolve independently, so without axis=None this layer
            # would draw a second copy of the row labels.
            y=alt.Y("row:O", axis=None),
            text=alt.Text("weight:Q", format=".2f"),
            color=alt.value(GROUND_COLORS[theme]),
        )
    )
    layers = [rects, labels]
    for axis in extra_axes:
        # An invisible layer that only carries the axis. It goes first, under
        # the cells, so it doesn't catch their tooltips.
        layers.insert(0, base.mark_rect(opacity=0).encode(y=alt.Y("row:O", axis=axis)))
    independent_y = alt.Resolve(axis=alt.AxisResolveMap(y="independent"))
    return alt.LayerChart(layer=layers, resolve=independent_y).properties(
        width=alt.Step(CELL_PX), height=alt.Step(CELL_PX)
    )
