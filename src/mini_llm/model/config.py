 # src/mini_llm/model/config.py

from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 100
    block_size: int = 120

    d_model: int = 256
    n_head: int = 8
    n_layer: int = 4

    dropout: float = 0.1

    