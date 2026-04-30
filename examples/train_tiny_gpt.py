import sys
import os
import torch


from mini_llm.model.transformer import TransformerBlock
from mini_llm.model.config import GPTConfig
from mini_llm.model.attention import CausalSelfAttention
from mini_llm.model.tiny_GPT import TinyGPT

if __name__ == "__main__":
    # 1. 创建配置
    config = GPTConfig()

    # 2. 创建你的 TinyGPT 模型
    model = TinyGPT(config)
    print("✅ 模型创建成功！")

    # 3. 构造测试输入 input_ids (B=2批次, T=10序列长度)
    B = 2
    T = 10
    input_ids = torch.randint(0, config.vocab_size, (B, T))

    # 4. 前向传播（不带target，只推理）
    print("\n==== 推理模式测试 ====")
    logits, loss = model(input_ids)
    print(f"输入 shape: {input_ids.shape}")
    print(f"输出 logits shape: {logits.shape}")
    print(f"loss: {loss}")

    # 5. 带target测试（训练模式，算loss）
    print("\n==== 训练模式测试 ====")
    targets = torch.randint(0, config.vocab_size, (B, T))
    logits, loss = model(input_ids, targets=targets)
    print(f"loss 值: {loss.item():.4f}")

    print("\n🎉 所有测试通过！")