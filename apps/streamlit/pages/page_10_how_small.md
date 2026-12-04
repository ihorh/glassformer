# How Small Can a Transformer Be?

One layer, one attention head, and just under 20,000 parameters are enough to
reverse eight digits. This model learns the task in about four seconds on a
laptop.

With a model this small, you can:

- Follow one sequence of digits from the input to the answer.
- See where in the input the model looks as it writes the answer.

A large language model works the same way, but it is far too big to follow like
this. So this chapter starts with the simplest version of the transformer, and
next we follow one sequence through the whole model.
