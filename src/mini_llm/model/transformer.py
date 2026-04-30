#src/mini_llm/model/transformer.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .attention import CausalSelfAttention


'''
------------------------------------------------------------------------------------------------------------
    x   
    → LayerNorm
    → CausalSelfAttention
    → residual add
    → LayerNorm
    → MLP
    → residual add
------------------------------------------------------------------------------------------------------------
'''

class MLP(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.d = config.d_model
        self.hidden_dim = int (8/3 * self.d)
        # SwiGLU 三路线性层（无偏置，大模型标配）
        self.w1 = nn.Linear(self.d, self.hidden_dim, bias=False)
        self.w2 = nn.Linear(self.d, self.hidden_dim, bias=False)
        self.w3 = nn.Linear(self.hidden_dim, self.d, bias=False)

    def forward(self,x):
         # SwiGLU 核心公式：SiLU(W1x) * W2x，再用 W3 降维
        gate = F.silu(self.w1(x))  # 门控分支
        value = self.w2(x)          # 特征分支
        return self.w3(gate * value)
    
class TransformerBlock(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config) 
        self.mlp = MLP(config)
        self.norm2 = nn.LayerNorm(config.d_model)

    def forward(self,x):
        x = x + self.attention(self.norm1(x))
        out = x + self.mlp(self.norm2(x))
        return out


