import streamlit as st

from config import GITHUB_REPO_URL

st.title("Glassformer")
st.header("Transformer Essentials")

"""
Transformers are easier to understand when you can watch one work. This book
builds a minimal transformer and trains it on toy tasks, small enough that a
laptop finishes training in minutes. Each task has a solution we know in
advance, so after training we can open the model and check whether it found
that solution.
"""

st.subheader("Why Transformers")

"""
Large language models such as GPT and Llama are transformers. The design comes
from the 2017 paper
[Attention Is All You Need](https://arxiv.org/abs/1706.03762). An LLM is built
from the same parts as the model in this book. It just has many more of them,
each far larger, and it trains on text. Some of what a small model learns
carries over, too. The induction heads you'll meet in this book also appear in
large models, where they seem to account for much of the models' ability to
learn from examples in the prompt
([Olsson et al., 2022](https://arxiv.org/abs/2209.11895)).

The paper's transformer has two halves: an encoder that reads a sentence, and a
decoder that writes its translation. Most of today's LLMs keep only the
decoder, and so does this book. In a decoder-only model, each position sees
only itself and the tokens before it, and the model predicts what comes next.
"""

st.subheader("The Three Tasks")

"""
- **Reversal.** The model writes its input backwards. To do that, each position
  has to look at its mirror position in the input.
- **Induction.** The model continues a sequence that repeats, by copying what
  came after the same token last time. One layer can't learn this, but two
  layers can.
- **Modular addition.** The model adds two numbers modulo a prime. This chapter
  is still to come.
"""

st.subheader("How to Read It")

f"""
Each page covers one idea, and later pages build on earlier ones, so read the
pages in order the first time. The pages under **The Model** introduce the
parts of a transformer: tokens, embeddings, attention, the MLP, and the
residual stream. Each task then gets a section that trains the model and looks
inside it.

You need some Python and a rough idea of how a neural network trains, but you
don't need to know transformers. The code, the training runs, and the tests
are on [GitHub]({GITHUB_REPO_URL}).
"""
