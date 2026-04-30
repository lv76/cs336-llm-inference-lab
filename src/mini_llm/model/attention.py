# src/mini_llm/model/attention.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class CausalSelfAttention(nn.Module):
    def __init__(self,config):
        super().__init__()
        assert config.d_model % config.n_head == 0

        self.d_model = config.d_model
        self.n_head = config.n_head
        self.head_dim = config.d_model // config.n_head
        self.block_size = config.block_size
        self.qkv_proj = nn.Linear(self.d_model,3*self.d_model)
        self.out_proj = nn.Linear(self.d_model,self.d_model)
        self.register_buffer("mask",torch.tril(torch.ones(config.block_size,config.block_size,dtype=torch.bool)))
        
    def forward(self,x):
        B,T,D = x.shape
        assert T <= self.block_size, f"序列长度 {T} 超过模型最大支持长度 {self.block_size}"
        Q,K,V = self.qkv_proj(x).split(self.d_model,-1)
        Q = Q.view(B,T,self.n_head, self.head_dim).transpose(2,1)
        K = K.view(B,T,self.n_head, self.head_dim).transpose(2,1)
        V = V.view(B,T,self.n_head, self.head_dim).transpose(2,1)
        Score = Q @ K.transpose(-2,-1) * (1/math.sqrt(self.head_dim)) #(B,n_head,T,T)
        Score = Score.masked_fill(~self.mask[None,None,:T,:T],-float('inf'))
        Attention_weight = F.softmax(Score , dim = -1) #(B,n_head,T,T)
        out = Attention_weight @ V  #(B,n_head,T,head_dim)
        out = out.transpose(1,2).contiguous().view(B,T,D)
        out = self.out_proj(out)
        return out