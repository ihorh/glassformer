from pydantic import BaseModel


class ModelParams(BaseModel):
    n_layers: int
    n_heads: int
    d_model: int
    d_mlp: int
    use_mlp: bool
    use_layernorm: bool


class TrainParams(BaseModel):
    steps: int
    batch_size: int
    lr: float
    weight_decay: float
    eval_every: int


class TaskParams(BaseModel):
    vocab_size: int
    seq_len: int
