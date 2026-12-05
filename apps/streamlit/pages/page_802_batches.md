# Appendix 2: Batches

A batch is a group of sequences, stacked as the rows of a table. The model
processes the rows together, for speed and convenience, but each one stays
independent of the others.

## Why Models Take Batches

Batches are faster, and that matters most in training, where the model works
through tens of thousands of sequences.

This book often runs the model on one input at a time, which is easier to
follow. The code still wraps that input in a list, to make a batch of one.

## The First Dimension

The batch is the first dimension of almost every tensor in the model. The token
ids have the shape (batch, position), and the scores have the shape (batch,
position, token). So in `logits[0, -1]`, the 0 picks the first sequence of the
batch, and the -1 picks its last position.

This book lists the batch dimension in shapes to be accurate. To follow what
the model does, you can usually ignore it and think of a single sequence.
