import re
from pathlib import Path
from typing import TYPE_CHECKING, Final

import altair as alt
import streamlit as st

from glassformer.model import Transformer
from glassformer.task import ReversalTask

if TYPE_CHECKING:
    from collections.abc import Sequence

RUN_DIR: Final[Path] = Path(__file__).parents[3] / "runs" / "reversal"
N_DIGITS: Final[int] = ReversalTask.INP_SEQ_LEN
DIGITS_PATTERN: Final = re.compile(rf"( *[0-9]){{{N_DIGITS}}} *")
INPUT_ERROR: Final[str] = "Type eight digits, such as '4 7 1 9 2 8 3 5'."


@st.cache_resource
def load_model() -> Transformer:
    return Transformer.load_transformer_from_dir(RUN_DIR)


def digits_input(*, input_key: str, default: str) -> list[int] | None:
    """Show the input box, and return its digits, or None after an error."""

    def parse_digits(text: str) -> list[int] | None:
        """Return the digits if `text` fits `DIGITS_PATTERN`, else None."""
        if not DIGITS_PATTERN.fullmatch(text):
            return None
        return [int(c) for c in text if c != " "]

    def space_digits() -> None:
        """Rewrite the input box's digits with one space between each pair."""
        digits = parse_digits(st.session_state[input_key] or "")
        if digits is not None:
            st.session_state[input_key] = " ".join(map(str, digits))

    st.session_state.setdefault(input_key, default)
    text = st.text_input(
        "Eight digits",
        key=input_key,
        validate=(f"^{DIGITS_PATTERN.pattern}$", INPUT_ERROR),
        on_change=space_digits,
    )
    digits = parse_digits(text or "")
    if digits is None:
        st.error(INPUT_ERROR)
    return digits


# The picked bar takes the app's accent, and the other bars a neutral gray.
PICK_COLORS: Final[dict[str, str]] = {"light": "#5366c0", "dark": "#7a90ee"}
OTHER_COLORS: Final[dict[str, str]] = {"light": "#8b949e", "dark": "#6e7681"}
TEXT_COLORS: Final[dict[str, str]] = {"light": "#31333f", "dark": "#fafafa"}


def scores_chart(scores: list[float], pick: int, *, vocabulary: Sequence[str]) -> alt.LayerChart:
    """Return a bar per token, with the picked one in the accent and labeled."""
    theme = st.context.theme.type or "dark"
    rows = [
        {"token": label, "score": score, "picked": i == pick}
        for i, (label, score) in enumerate(zip(vocabulary, scores, strict=True))
    ]
    bars = (
        alt.Chart(alt.Data(values=rows))
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("token:N", sort=None, title="Token", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("score:Q", title="Score"),
            color=alt.when(alt.datum.picked)
            .then(alt.value(PICK_COLORS[theme]))
            .otherwise(alt.value(OTHER_COLORS[theme])),
            tooltip=[alt.Tooltip("token:N", title="Token"), alt.Tooltip("score:Q", title="Score", format=".2f")],
        )
    )
    label = (
        bars.transform_filter(alt.datum.picked)
        .mark_text(dy=-8)
        .encode(text=alt.Text("score:Q", format=".2f"), color=alt.value(TEXT_COLORS[theme]))
    )
    return alt.LayerChart(layer=[bars, label])
