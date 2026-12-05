# Appendix 3: Reading a Model

In our reversal model, the attention weights point at the digit that gets the
highest score, because the task only copies digits and the model has a single
attention step. Large language models offer no such shortcut. This appendix
gives a short tour of interpretability, the research on why such models are
hard to read and what can be read in them.

## Attention Weights in an LLM

A large model runs attention many times. Llama 3 405B, the large model that
[Appendix 1: How LLMs Differ](/how-llms-differ) compares with ours, has 126
layers, one after another, and each layer runs 128 attention heads side by
side. Each head computes its own attention weights, so the model computes
126 × 128 = 16,128 sets of weights for every token it reads. The heads' results
add up, and each layer builds on the ones before it, so any one set shows only a
small part of what the model does.

Even in smaller models, attention weights can mislead. A 2019 study,
[Attention is not Explanation](https://arxiv.org/abs/1902.10186), looked at
the text models of that time. It found that very different attention weights
often led to the same prediction, so the weights can't be the whole reason for
it. A reply the same year, titled
[Attention is not not Explanation](https://arxiv.org/abs/1908.04626), argued
that the answer depends on what counts as an explanation.

## Model Weights

The model weights, the numbers a model learned in training, are no easier to
read. They carry no labels, and a single neuron, one unit inside the model,
often responds to several unrelated things. Researchers call this
polysemanticity.
[Toy Models of Superposition](https://arxiv.org/abs/2209.10652) (2022)
explains it with small models built to study it. A model tracks features,
properties of its input such as the language of a text. It can track extra
features, beyond one per neuron, by overlapping them in the same neurons,
which the paper calls superposition.

## What Researchers Do

- **Circuits.** Researchers trace circuits, small groups of parts such as
  attention heads that work together. A well-known one is the induction head,
  described in
  [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)
  (2022). It looks back for an earlier copy of the current token, finds the
  token that came after it, and predicts that token again. So after
  `… A B … A`, it predicts `B`. This project also trains a small two-layer
  model on repeated sequences, and that model learns the same circuit.
- **Features.** In 2024, Anthropic
  [mapped millions of features](https://www.anthropic.com/research/mapping-mind-language-model)
  inside Claude 3 Sonnet, each spread over many neurons. One feature responds
  to the Golden Gate Bridge, whether a text names it in English, Japanese, or
  Russian, or the input is a picture of it. Other features respond to more
  abstract things, such as bugs in code or keeping secrets.
