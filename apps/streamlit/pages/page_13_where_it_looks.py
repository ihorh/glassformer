from typing import Final

import streamlit as st
import torch

from glassformer.task import ReversalTask
from pages_code import page_12_code
from pages_code import page_13_code as code

EXAMPLE: Final[str] = "4 7 1 9 2 8 3 5"
SEPARATOR: Final[int] = ReversalTask.SEP_TOKEN
INPUT_KEY: Final[str] = "look_digits"
VOCABULARY: Final[list[str]] = [*map(str, range(10)), "|"]

# The page only runs the model, so autograd has nothing to record.
torch.set_grad_enabled(False)

st.title("Where the Model Looks")

f"""
To reverse `{EXAMPLE}` by hand, you might put a finger on the last digit,
write it down, and move the finger one digit to the left. The model works in
much the same way. On each pass, attention picks out one position in the
sequence, and the model writes the digit it finds there.

The code and charts below run on the digits in this box. You can type any
eight digits instead.
"""

model = page_12_code.load_model()
digits = page_12_code.digits_input(input_key=INPUT_KEY, default=EXAMPLE)
if digits is None:
    st.stop()

"""
## Pass 1

So far, we have looked at pass 1 from the outside. The model reads nine
tokens, the eight digits and the separator, and computes 11 scores, one for
each token that could come next. The code that runs the model then takes the
token with the highest score as the next digit.

A transformer is built from several kinds of steps, and attention is the only
one that brings information from different tokens together. Every other step
works on each token separately. Attention gives each of the nine tokens a
number between 0 and 1, called an attention weight, and the nine weights add
up to 1. A weight says how much attention draws on its token. When a weight is
large, we say the model looks at that token.

The model computes attention weights from the tokens it reads, and it computes
them again each time it runs.
"""

with st.container(key="note-weights"):
    """
**Don't confuse attention weights with model weights.**

- **Model weights**, also called parameters, are the numbers the model learned
  in training. Our model has just under 20,000 of them.
- **They stay fixed** after training. Every run uses the same model weights,
  whatever digits you type.
"""

"""
The code below runs pass 1 and shows its nine attention weights.
"""

torch.set_printoptions(precision=2, linewidth=200, sci_mode=False)  # pyright: ignore[reportUnknownMemberType]
with st.echo():
    sequence = [*digits, SEPARATOR]
    output = model(torch.tensor([sequence]))  # (1)
    weights = output.patterns[0][0, 0, -1]  # (2)
    look = int(weights.argmax())  # (3)

    with st.container(border=True):
        st.caption("Output")
        st.write(
            f"- Weights: `{weights}`\n"
            f"- Sum of the weights: {float(weights.sum()):.2f}\n"
            f"- Index of the highest weight: {look}\n"
            f"- Token at that index: {VOCABULARY[sequence[look]]}\n"
        )

with st.container(key="lines-first"):
    st.caption("Line by line")
    # unsafe_allow_html for the link, which opens in the same tab.
    st.markdown(
        """
- **(1)** Runs the model once and keeps its whole output, not only the
  scores. The section
  <a href="/running-the-model" target="_self">Running the Model</a>, earlier
  in this chapter, explains this code line by line.
- **(2)** `patterns` holds the attention weights, one entry per layer, and
  `[0]` picks the model's only layer. Then `[0, 0, -1]` picks, in turn, the
  only sequence in the batch, the only attention head, and the last set of
  weights. That set, `weights`, holds one weight for each of the nine tokens.
  Attention computes other sets too.
- **(3)** `weights.argmax()` finds the index of the highest weight. The token
  at that index is the one the model looks at.
""",
        unsafe_allow_html=True,
    )

tokens = [VOCABULARY[token] for token in sequence]
pick = VOCABULARY[int(output.logits[0, -1].argmax())]

"""
The chart below draws the nine weights as a row of colored cells. Under each
cell are its token and, below that, its index. The larger the weight, the more
its cell stands out.
"""

st.altair_chart(
    code.passes_heatmap([weights.tolist()], tokens=tokens, with_legend=False),
    width="content",
)

f"""
The highest weight, {float(weights[look]):.2f}, sits on the {tokens[look]} at
index {look}, so, on pass 1, attention draws almost entirely on that token.
Here, {pick} gets the highest score.

## All Eight Passes

Each pass reads the tokens of the pass before, plus the digit that pass added.
The code below runs all eight passes, keeps the last set of attention weights
from each, and stacks the sets into a grid with a row for each pass.
"""

with st.echo():
    sequence = [*digits, SEPARATOR]
    grid = torch.zeros(8, 16)  # (1)
    for k in range(8):
        output = model(torch.tensor([sequence]))
        weights = output.patterns[0][0, 0, -1]  # (2)
        grid[k, : len(weights)] = weights  # (3)
        sequence.append(int(output.logits[0, -1].argmax()))  # (4)

with st.container(key="lines-all"):
    st.caption("Line by line")
    """
- **(1)** Makes a grid of zeros, with a row for each pass and a column for
  each position. Pass 8 reads 16 tokens, the most of any pass, so the grid
  needs 16 columns.
- **(2)** Takes the last set of weights.
- **(3)** Copies the weights into the pass's row. Pass 1 reads 9 tokens, so
  its row fills the first 9 columns, and the rest stay 0. Each later pass
  fills one more.
- **(4)** Adds the digit with the highest score, so the next pass reads it.
"""

"""
The chart below draws the grid, with a scale beside it that shows which color
stands for which weight.
"""

tokens = [VOCABULARY[token] for token in sequence[:16]]
grid_rows = [[float(weight) for weight in row] for row in grid]
st.altair_chart(
    code.passes_heatmap(grid_rows, tokens=tokens, with_legend=True),
    width="content",
)

"""
How to read the grid:

- **A row** is one pass, with pass 1 at the top. Its weights add up to 1.
- **A column** is one position, labeled with the token it holds: the eight
  digits of the input, the separator, and then the digits of the answer.
- **The empty cells** are positions that didn't exist yet on that pass.
- **The largest weights** run along a diagonal. On pass 1, the model looks at
  the last digit of the input, on pass 2 at the one before it, and on pass 8
  at the first. The diagonal is the reversal itself, with the model looking
  one digit further to the left on each pass.

## Positions, Not Digits

Try other digits in the box, even `1 1 1 1 1 1 1 1`. The answer changes, but
the grid hardly moves. On each pass, the model looks at the same position,
whatever digit sits there. We tried 4,096 random inputs, and on every one, the
highest weight of each pass sat on the same position as in the grid above. No
weight moved by more than 0.03 from its average over those inputs.

So attention finds a digit by where it sits, not by what it is. To do that,
the model must tell one position from another, and later in this chapter we
see how.

## The Attention Matrix

Papers and explainers often draw attention as a square grid, called the
attention matrix. On every pass, attention computes a set of weights for each
token the model reads, not only the last set. On pass 8, which reads 16
tokens, the 16 sets make a 16 by 16 matrix, one set per row. Only the last set
affects the next digit.

The grid above is part of that matrix. Pass 1 read 9 tokens, at indices 0 to
8, so its last set is the set for index 8. Pass 2's last set is the set for
index 9, and so on, up to pass 8 and index 15. In the matrix, these sets are
the last eight rows.

These rows stay the same from pass to pass. The set for an index depends only
on the tokens up to that index, and later passes add tokens only after it. So
the set for index 8 comes out the same on pass 8 as on pass 1, and so does
every other set. The code below runs the model once on the 16 tokens of pass
8, keeps all 16 sets, and checks that the last eight match the grid.
"""

with st.echo():
    output = model(torch.tensor([sequence[:16]]))  # (1)
    matrix = output.patterns[0][0, 0]  # (2)
    same = torch.allclose(matrix[8:], grid, atol=1e-6)  # (3)

    with st.container(border=True):
        st.caption("Output")
        st.write(f"Shape of the matrix: `{tuple(matrix.shape)}`")
        st.write(f"The last eight rows match the grid: {same}")

with st.container(key="lines-matrix"):
    st.caption("Line by line")
    """
- **(1)** Runs the model once on the 16 tokens that pass 8 read: the input,
  the separator, and the first seven digits of the answer.
- **(2)** Leaves out the `-1`, so it keeps all 16 sets of weights, one row
  for each index. That is the attention matrix, which the code calls a
  pattern.
- **(3)** Compares rows 8 to 15 of the matrix with the grid.
  `torch.allclose` allows for rounding in the last digits of each number.
"""

"""
The chart below draws the matrix. Left of each row are its index and its
token. On the right, the eight rows from the grid also show which pass they
came from.
"""

st.altair_chart(
    code.matrix_heatmap(matrix.tolist(), tokens=tokens, n_passes=8),
    width="content",
)

"""
How to read the matrix:

- **A row** holds the set of weights for one index, so it shows where the
  model looks from that index. **A column** is an index the model can look at.
- **The last eight rows** are the grid from the eight passes, cell for cell.
- **The empty triangle** above the diagonal comes from a rule built into the
  model: from each index, it looks only at that index and the ones before it.
- **The first eight rows** are the sets for the input digits, and they follow
  no clear pattern. From index 0, the model can look only at index 0, so the
  first row's one weight is 1.
"""

with st.container(key="note-first-rows"):
    """
**Why the first eight rows have no pattern.** They come from the input
positions. Training rewarded only the predictions starting at the separator,
so it never shaped these rows.
"""

"""
## Weights and Scores

Attention weights and scores are different numbers. The scores are the
model's output, 11 of them, and the code picks the next digit from them. The
attention weights come from a step inside the model, one weight for each token
it reads. In our model, the weights and the scores point to the same digit,
and that is by design. Reversal only copies digits from the input, so the
digit the model looks at is also the digit that should get the highest score.
"""


st.markdown(
    """
In a large language model, the two rarely line up like this. Working out what
such a model computes, and why, is a research field of its own, called
interpretability. The appendix
<a href="/reading-a-model" target="_self">Reading a Model</a> gives a short
tour of it.
""",
    unsafe_allow_html=True,  # for the link, which opens in the same tab.
)
