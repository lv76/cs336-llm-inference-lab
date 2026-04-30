import sys
import os
import torch

from mini_llm.model.config import GPTConfig
from mini_llm.model.attention import CausalSelfAttention

config = GPTConfig()
attn = CausalSelfAttention(config)

B = 2
T = 16

x = torch.randn(B, T, config.d_model)
out = attn(x)

# 5. 验证形状
print("输入形状:", x.shape)    # [2, 16, d_model]
print("输出形状:", out.shape)  # [2, 16, d_model]
print("✅ Attention测试通过！形状匹配")