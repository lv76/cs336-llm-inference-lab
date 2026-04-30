#src/mini_llm/model/tiny_GPT.py

'''
-----------------------------------------------------------------------------------------------------------
input_ids: (B, T)
↓
token embedding
x: (B, T, d_model)
↓
position embedding
x: (B, T, d_model)
↓
TransformerBlock x n_layer
x: (B, T, d_model)
↓
final LayerNorm
x: (B, T, d_model)
↓
lm_head
logits: (B, T, vocab_size)
------------------------------------------------------------------------------------------------------------
'''


import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.model.transformer import TransformerBlock

class TinyGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.block_size, config.d_model)
        self.block = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.laynorm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size)

    def forward(self, input_ids, targets=None):
        B, T = input_ids.shape
        
        tok_emb = self.token_embedding(input_ids)
        pos = torch.arange(0, T, device=input_ids.device)
        pos_emb = self.position_embedding(pos)
        x = tok_emb + pos_emb

        for block in self.block:
            x = block(x)

        x = self.laynorm(x)
        logits = self.lm_head(x)
        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.view(B * T, -1),
                targets.view(B * T)
            )
            
        return logits, loss

        




