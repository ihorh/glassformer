"""A decoder-only transformer, small enough to read in one sitting.

Tokens enter as vectors in the residual stream, a tensor of shape
(batch, position, d_model). Each block reads the stream and adds its result
back to it, so the stream is a running sum of everything the layers wrote.
Attention moves information between positions, and the MLP computes within a
position. The unembedding turns the final stream into one score per vocabulary
token at every position, and those scores are the logits.
"""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from glassformer.config import ModelParams, TaskParams


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """The shape of a Transformer, and which parts it uses.

    Attributes
    ----------
    vocab_size
        Number of distinct tokens.
    seq_len
        Longest sequence the model accepts. The positional embedding has one
        row per position, so the model cannot read past it.
    n_layers
        Number of blocks.
    n_heads
        Attention heads per block. It must divide d_model.
    d_model
        Width of the residual stream.
    d_mlp
        Hidden width of each MLP. Unused when use_mlp is False.
    use_mlp
        Whether each block has an MLP after its attention.
    use_layernorm
        Whether a LayerNorm comes before each attention, each MLP, and the
        unembedding.
    """

    vocab_size: int
    seq_len: int
    n_layers: int
    n_heads: int
    d_model: int
    d_mlp: int
    use_mlp: bool
    use_layernorm: bool

    @classmethod
    def from_config_params(cls, task_params: TaskParams, model_params: ModelParams) -> Self:
        return cls(
            vocab_size=task_params.vocab_size,
            seq_len=task_params.seq_len,
            n_layers=model_params.n_layers,
            n_heads=model_params.n_heads,
            d_model=model_params.d_model,
            d_mlp=model_params.d_mlp,
            use_mlp=model_params.use_mlp,
            use_layernorm=model_params.use_layernorm,
        )


@dataclass(frozen=True, slots=True)
class TransformerOutput:
    """The logits, plus what the analysis reads from inside the model.

    Attributes
    ----------
    logits
        Shape (batch, position, vocab). The scores at position i predict the
        token at position i + 1.
    patterns
        One attention pattern per block, each of shape
        (batch, head, query, key).
    residuals
        The residual stream before the first block and after each block, so
        n_layers + 1 tensors of shape (batch, position, d_model).
    """

    logits: Tensor
    patterns: tuple[Tensor, ...]
    residuals: tuple[Tensor, ...]


class Attention(nn.Module):
    """Causal multi-head self-attention, written out by hand.

    Every position emits three vectors: a query (what it looks for), a key
    (what it holds), and a value (what it passes on when chosen). The score of
    query position i against key position j is the dot product of their
    vectors. A softmax over j turns row i of the scores into weights that sum
    to 1, and position i receives the weighted sum of the values. That row of
    weights is the attention pattern, which the analysis plots.

    The causal mask sets every score with j > i to minus infinity before the
    softmax, so those weights come out exactly 0, and no position sees a later
    one. Each head runs this on its own slice of d_model, with its own queries
    and keys. The output projection then mixes the heads' results and writes
    them back into the residual stream.
    """

    causal_mask: Tensor

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.d_model % config.n_heads != 0:
            msg = f"n_heads ({config.n_heads}) must divide d_model ({config.d_model})"
            raise ValueError(msg)
        self.n_heads = config.n_heads
        self.d_head = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)
        # True where query i may see key j, which is on and below the diagonal.
        # A buffer moves with the model between devices but is not trained.
        mask = torch.ones(config.seq_len, config.seq_len, dtype=torch.bool).tril()
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Mix information between positions.

        Parameters
        ----------
        x
            Shape (batch, position, d_model).

        Returns
        -------
        output
            Shape (batch, position, d_model).
        pattern
            Shape (batch, head, query, key). Each row sums to 1.
        """
        n_batch, n_positions, d_model = x.shape
        q, k, v = (self._split_heads(t) for t in self.qkv(x).split(d_model, dim=-1))
        # Without the scaling, the scores grow with d_head, and the softmax
        # saturates into a one-hot that passes almost no gradient.
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)  # (batch, head, query, key)
        mask = self.causal_mask[:n_positions, :n_positions]
        pattern = scores.masked_fill(~mask, float("-inf")).softmax(dim=-1)
        mixed = pattern @ v  # (batch, head, query, d_head)
        merged = mixed.transpose(1, 2).reshape(n_batch, n_positions, d_model)
        return self.out(merged), pattern

    def _split_heads(self, t: Tensor) -> Tensor:
        """Give each head its own d_head-wide slice of d_model.

        The shape goes from (batch, position, d_model) to
        (batch, head, position, d_head).
        """
        n_batch, n_positions, _ = t.shape
        return t.view(n_batch, n_positions, self.n_heads, self.d_head).transpose(1, 2)


class MLP(nn.Module):
    """Two linear layers with a GELU between them.

    It acts on each position separately, with the same weights at every
    position, so it computes on what attention has gathered but moves nothing
    between positions.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.up = nn.Linear(config.d_model, config.d_mlp, bias=False)
        self.down = nn.Linear(config.d_mlp, config.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Map (batch, position, d_model) to the same shape."""
        return self.down(nn.functional.gelu(self.up(x)))


class Block(nn.Module):
    """One attention step and an optional MLP step, each added to the stream.

    Each step reads a normalized copy of the stream and adds its output to the
    stream itself, as ``x = x + step(norm(x))``. The addition is the residual
    connection. It gives gradients a direct path to early layers, and it is
    why the stream can be read as a sum of what each step wrote.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm_attn = _norm(config)
        self.attn = Attention(config)
        self.norm_mlp = _norm(config)
        self.mlp = MLP(config) if config.use_mlp else None

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return the updated stream and the attention pattern.

        Parameters
        ----------
        x
            Shape (batch, position, d_model).

        Returns
        -------
        stream
            Shape (batch, position, d_model).
        pattern
            Shape (batch, head, query, key).
        """
        attn_out, pattern = self.attn(self.norm_attn(x))
        x = x + attn_out
        if self.mlp is not None:
            x = x + self.mlp(self.norm_mlp(x))
        return x, pattern


class Transformer(nn.Module):
    """Embeddings, a stack of blocks, and the unembedding.

    The token embedding gives each token a learned vector. Attention by itself
    cannot tell positions apart, so a learned positional embedding adds a
    second vector for each position.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.seq_len, config.d_model)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.norm_final = _norm(config)
        self.unembed = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(_init_weights)

    def forward(self, tokens: Tensor) -> TransformerOutput:
        """Run the model on a batch of token ids.

        Parameters
        ----------
        tokens
            Integer token ids of shape (batch, position).
        """
        n_positions = tokens.shape[1]
        if n_positions > self.config.seq_len:
            msg = f"got {n_positions} positions, but seq_len is {self.config.seq_len}"
            raise ValueError(msg)
        positions = torch.arange(n_positions, device=tokens.device)
        # (position, d_model) broadcasts over the batch axis.
        x = self.token_embedding(tokens) + self.position_embedding(positions)  # (batch, position, d_model)
        residuals = [x]
        patterns: list[Tensor] = []
        for block in self.blocks:
            x, pattern = block(x)
            residuals.append(x)
            patterns.append(pattern)
        logits = self.unembed(self.norm_final(x))
        return TransformerOutput(logits=logits, patterns=tuple(patterns), residuals=tuple(residuals))


def _norm(config: ModelConfig) -> nn.Module:
    """Return a LayerNorm, or a no-op when the config turns LayerNorm off."""
    if config.use_layernorm:
        return nn.LayerNorm(config.d_model, bias=False)
    return nn.Identity()


def _init_weights(module: nn.Module) -> None:
    """Draw every linear and embedding weight from N(0, 0.02²).

    PyTorch's defaults differ by layer type, and nn.Embedding draws from
    N(0, 1), which starts the stream far larger than the linear layers' output.
    """
    if isinstance(module, nn.Linear | nn.Embedding):
        nn.init.normal_(module.weight, std=0.02)
