# glassformer

## Transformer Essentials

Train a small transformer to write eight digits backwards, then look inside it.
To write each digit, the model looks back at the input digit in the mirror
position and nearly ignores the rest. Nobody wrote that rule into the model. It
learned the rule from examples.

This book does the same for three tasks. Each has a solution we know in
advance, so after training we can check whether the model uses that solution,
not only whether its answers are right. A laptop trains each model in minutes.

### The Three Tasks

- **Reversal.** The model reads eight digits, such as `4 7 1 9 2 8 3 5`, and
  writes them in reverse: `5 3 8 2 9 1 7 4`.
- **Induction.** The model continues a run of tokens that repeats, by copying
  what came after the same token last time. After `q k a b c d a b` comes `c`,
  because `c` followed `b` the first time. A one-layer model gets most of these
  predictions wrong, and a two-layer model gets nearly all of them right.
- **Modular addition.** The model adds two numbers modulo a prime, as in
  `9 + 7 = 3 (mod 13)`. This chapter is still to come.

### Why Transformers

Large language models such as GPT, Claude, and Llama are transformers. Here is
how the models in this book relate to them:

- **Same basic design.** The transformer comes from the 2017 paper
  [Attention Is All You Need](https://arxiv.org/abs/1706.03762), where it has
  two halves, an encoder and a decoder. Most LLMs keep only the decoder, which
  predicts the next token from the ones before it, and so do our models.
- **Far smaller.** Our models have tens of thousands of parameters and train on
  a laptop in minutes. Meta trained the largest Llama 3 model, with 405 billion
  parameters, on up to 16K GPUs.
- **Shared mechanisms.** The induction heads you'll meet in this book also
  appear in large models. There they seem to account for much of the models'
  ability to learn from examples in the prompt
  ([Olsson et al., 2022](https://arxiv.org/abs/2209.11895)).

The appendix [How LLMs Differ](/how-llms-differ) compares our models with a
large LLM in more detail.

### Before You Start

- **What you need.** Some Python and a rough idea of how a neural network
  trains. You don't need to know transformers.
- **The code.** The models, the training runs, and the tests are on
  [GitHub](https://github.com/ihorh/glassformer).
