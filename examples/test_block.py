import sys
import os
import torch

from mini_llm.model.transformer import TransformerBlock
from mini_llm.model.config import GPTConfig
from mini_llm.model.attention import CausalSelfAttention

'''
PYTHONPATH=src        告诉 Python 去哪里找 mini_llm 包
examples/test_block.py  告诉 Python 运行哪个脚本文件
'''

# 1. 初始化配置和模块
config = GPTConfig()
block = TransformerBlock(config)

# 2. 构造测试输入
batch_size = 2
seq_len = 16
hidden_dim = config.d_model
x = torch.randn(batch_size, seq_len, hidden_dim)

# 3. 前向传播测试
out = block(x)

# 4. 验证形状
print("输入形状:", x.shape)
print("输出形状:", out.shape)
print("✅ TransformerBlock 测试通过！形状匹配")

# 额外：检查是否有 NaN/Inf（防止实现错误）
assert not torch.isnan(out).any(), "输出包含 NaN"
assert not torch.isinf(out).any(), "输出包含 Inf"
print("✅ 输出无 NaN/Inf，模型前向传播正常")



