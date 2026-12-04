from typing import Final

import streamlit as st
import torch

from config import GITHUB_REPO_URL
from glassformer.task import ReversalTask
from pages_code import page_12_code as code

EXAMPLE: Final[str] = "4 7 1 9 2 8 3 5"
SEPARATOR: Final[int] = ReversalTask.SEP_TOKEN
INPUT_KEY: Final[str] = "run_digits"
VOCABULARY: Final[list[str]] = [*map(str, range(10)), "|"]

# The page only runs the model, so autograd has nothing to record.
torch.set_grad_enabled(False)

st.title("Running the Model")

f"""
Here the trained model runs on the same input as before, `{EXAMPLE}`. You can
type any eight digits instead.
"""

model = code.load_model()
digits = code.digits_input(input_key=INPUT_KEY, default=EXAMPLE)
if digits is None:
    st.stop()

"""
## The First Pass

The code below runs each time you change the input. Under it, one box shows
the output, and another explains each numbered line.
"""

torch.set_printoptions(precision=2, linewidth=200, sci_mode=False)  # pyright: ignore[reportUnknownMemberType]
with st.echo():
    sequence = [*digits, SEPARATOR]  # (1) the eight digits from the box above
    tokens = torch.tensor([sequence])  # (2) a batch of one sequence
    scores_all = model(tokens).logits  # (3)
    scores = scores_all[0, -1]  # (4) row 0, last position
    score_max = float(scores.max())  # (5)
    pick = int(scores.argmax())  # (6)

    with st.container(border=True):  # (7) write output below
        st.caption("Output")
        st.write(
            f"- Input: `{tokens}`, where `10` is the id of the separator, `|`\n"
            f"- Scores: `{scores}`\n"
            f"- Highest score: {score_max:.2f}\n"
            f"- Index of the highest score: {pick}\n"
        )

with st.container(key="lines-first"):
    st.caption("Line by line")
    # unsafe_allow_html for the link to Batches, which opens in the same tab.
    st.markdown(
        """
- **(1)** Puts the separator, 10, after the eight digits. On pass 1, this
  is the whole sequence the model reads.
- **(2)** Turns the list into a tensor, PyTorch's array type. The model reads
  sequences in batches, so the extra brackets make a batch of one. The
  <a href="/batches" target="_self">Batches</a> appendix explains why.
- **(3)** Runs the model once. It returns `logits`, a score for each of the
  11 tokens at each of the 9 positions.
- **(4)** `[0, -1]` takes the only sequence in the batch and its last
  position. At that position, the model gives each token in the vocabulary a
  score. A score says how likely its token is to be the first digit of the
  answer.
- **(5)** `scores.max()` finds the highest of the 11 scores.
- **(6)** `scores.argmax()` finds the index of the highest score, which is the
  token id of the next digit.
""",
        unsafe_allow_html=True,
    )

with st.container(key="note-model"):
    f"""
- **The model.** `model` is the transformer trained for the reversal task. The
  page loads it behind the scenes from
  [runs/reversal/model.pt]({GITHUB_REPO_URL}/blob/main/runs/reversal/model.pt)
  in the repository.
- **Eight digits only.** For simplicity, the model was trained only on inputs
  of exactly eight digits. Later in this chapter, that fixed length helps us see
  exactly how it works.
- **Live code.** All the code on this page runs live, each time you change the
  input.
"""

f"""
The chart below shows all 11 scores. The highest, {score_max:.2f}, goes to
{VOCABULARY[pick]}, so the model writes {VOCABULARY[pick]}.
"""

st.altair_chart(code.scores_chart(scores.tolist(), pick, vocabulary=VOCABULARY), width="stretch")

"""
## All Eight Passes

Each pass runs the model on the input, the separator, and the digits written
so far, then adds the digit with the highest score.
"""

with st.echo():
    sequence = [*digits, SEPARATOR]  # (1)
    for _ in range(8):  # (2)
        scores = model(torch.tensor([sequence])).logits[0, -1]  # (3)
        sequence.append(int(scores.argmax()))  # (4)
    answer = sequence[-8:]  # (5) the eight digits the model wrote

    with st.container(border=True):
        st.caption("Output")
        st.write(f"Answer: `{answer}`")

expected = digits[::-1]
if answer != expected:
    n_right = sum(a == e for a, e in zip(answer, expected, strict=True))
    expected_text = " ".join(map(str, expected))
    st.warning(
        "Congratulations, you found an input the model can't reverse. The input "
        f"reversed is `{expected_text}`, and the model got {n_right} of the eight "
        "digits right."
    )

with st.container(key="lines-all"):
    st.caption("Line by line")
    """
- **(1)** Starts again from the eight digits and the separator.
- **(2)** Runs eight passes, one for each digit of the answer.
- **(3)** Runs the model on `sequence` and takes the scores for the next digit.
- **(4)** Adds the digit with the highest score to the end of the sequence,
  so the next pass reads it.
- **(5)** Keeps the last eight items of the sequence, which are the digits
  the model wrote.
"""
