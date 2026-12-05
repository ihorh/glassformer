# Appendix 1: How LLMs Differ

Large language models are built from the same basic parts as the models in
this book. This appendix puts our models next to a large LLM and lists where
they differ.

## Side by Side

Meta publishes the design of its Llama models, so the largest Llama 3 model
makes a good comparison. Our column shows the two-layer model that learns the
induction task.

| | Our induction model | Llama 3 405B |
| --- | --- | --- |
| Parameters | about 43,000 | 405 billion |
| Layers | 2 | 126 |
| Model dimension, the length of each token's vector | 64 | 16,384 |
| Attention heads per layer | 1 | 128 |
| Vocabulary | 50 tokens | 128,000 tokens |
| Context window | 48 tokens | up to 128K tokens |
| Position encoding | a learned vector per position | RoPE |
| MLP | turned off for this task (GELU when on) | SwiGLU |
| Training data | toy sequences, generated on the fly | 15.6 trillion tokens of text |
| Hardware | a laptop | up to 16K H100 GPUs |

The Llama 3 figures come from Meta's paper,
[The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024).

## What Isn't Published

Not every company publishes its design.

- **GPT-4.** OpenAI's [GPT-4 report](https://arxiv.org/abs/2303.08774) (2023)
  calls GPT-4 "a Transformer-based model pre-trained to predict the next token
  in a document". It gives no further details of the architecture, not even
  the model's size.
- **Claude.** Anthropic doesn't publish Claude's architecture either. Its
  [research on Claude 3.5 Haiku](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)
  (2025) describes the model as a transformer built from attention and MLP
  layers.

## Where They Probably Differ

The open models differ from ours in a few places. Our guess is that GPT-4 and
Claude differ in the same places.

- **Positions.** Llama 3 encodes each token's position with RoPE, which
  rotates the query and key vectors of attention by an angle that depends on
  the position. Our models add a learned vector for each position instead.
- **Experts.** Some open models, such as
  [Mixtral](https://arxiv.org/abs/2401.04088) and
  [DeepSeek-V3](https://arxiv.org/abs/2412.19437), split the MLP into many
  "experts", and each token goes through only a few of them.
- **Attention heads.** Large models also build their attention heads in more
  involved ways, mostly to save memory when they write long texts.
