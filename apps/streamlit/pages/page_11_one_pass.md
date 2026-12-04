# One Pass through the Model

Here we follow the model as it writes one answer. Each step gets a closer look
later in this chapter.

## Writing the Answer

The model writes the answer one digit at a time. Each pass reads the input, a
separator, and the digits written so far, then adds one more digit. For the
input `4 7 1 9 2 8 3 5`, with the separator written as `|`, the passes go like
this:

| Pass | Reads | Writes |
| --- | --- | --- |
| 1 | `4 7 1 9 2 8 3 5 \|` | 5 |
| 2 | `4 7 1 9 2 8 3 5 \| 5` | 3 |
| 3 | `4 7 1 9 2 8 3 5 \| 5 3` | 8 |
| 4 | `4 7 1 9 2 8 3 5 \| 5 3 8` | 2 |
| 5 | `4 7 1 9 2 8 3 5 \| 5 3 8 2` | 9 |
| 6 | `4 7 1 9 2 8 3 5 \| 5 3 8 2 9` | 1 |
| 7 | `4 7 1 9 2 8 3 5 \| 5 3 8 2 9 1` | 7 |
| 8 | `4 7 1 9 2 8 3 5 \| 5 3 8 2 9 1 7` | 4 |

## Inside One Pass

Each pass runs the same steps. Only the first and the last follow fixed rules.
The model learned the rest during training.

| Step | What happens |
| --- | --- |
| Tokens | Each symbol gets an id. Digits keep their value, and the separator is 10. |
| Token embedding | Each id becomes a vector of 64 numbers. |
| Position embedding | The model encodes each token's position in the sequence along with its id, so it can distinguish a token, for example one with id `5`, from the same token elsewhere. |
| Attention | Attention works out where in the input to look for the next digit. |
| Unembedding | Every digit, and the separator too, gets a score for how likely it is to come next. |
| Pick | The token with the highest score at the last position is the next digit. |

Next, we run the trained model on the input `4 7 1 9 2 8 3 5` and watch it pick
each digit.
