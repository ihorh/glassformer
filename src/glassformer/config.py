import tomllib
from typing import TYPE_CHECKING, Final, Literal, Self, get_args

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from collections.abc import Collection

type TaskName = Literal["reversal", "induction"]

TASK_NAMES: Final[Collection[TaskName]] = get_args(TaskName.__value__)


class ModelConfig(BaseModel):
    task_params: TaskParams
    model_params: ModelParams

    @classmethod
    def model_validate_toml(cls, toml_data: str) -> Self:
        return cls.model_validate(tomllib.loads(toml_data))


class ModelTrainConfig(ModelConfig):
    train_params: TrainParams


class ModelParams(BaseModel):
    """The shape of a Transformer, and which parts it uses.

    Attributes
    ----------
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

    model_config = ConfigDict(extra="forbid")

    n_layers: int
    n_heads: int
    d_model: int
    d_mlp: int
    use_mlp: bool
    use_layernorm: bool


class TrainParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int
    steps: int
    batch_size: int
    lr: float
    weight_decay: float
    eval_every: int


class TaskParams(BaseModel):
    """What a task fixes about the Transformer that learns it.

    Attributes
    ----------
    vocab_size
        Number of distinct tokens.
    seq_len
        Longest sequence the model accepts. The positional embedding has one
        row per position, so the model cannot read past it.
    """

    model_config = ConfigDict(extra="forbid")

    name: TaskName
    vocab_size: int
    seq_len: int
