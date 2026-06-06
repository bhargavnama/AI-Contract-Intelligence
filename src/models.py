import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class BaselineModel(nn.Module):
    """
    Baseline Neural Network Model.
    Architecture: Input -> Embedding -> Global Average Pooling -> Dense -> Output
    """
    def __init__(self, vocab_size, embedding_dim, num_classes):
        super(BaselineModel, self).__init__()
        # vocab_size includes <PAD>=0 and <UNK>=1
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.fc = nn.Linear(embedding_dim, num_classes)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len)
        embedded = self.embedding(x)  # shape: (batch_size, seq_len, embedding_dim)
        
        # Calculate mask to ignore padding tokens in the average pooling
        mask = (x != 0).float().unsqueeze(-1)  # shape: (batch_size, seq_len, 1)
        masked_embedded = embedded * mask
        
        # Global Average Pooling (sum and divide by actual length of each sequence)
        sum_embedded = torch.sum(masked_embedded, dim=1)  # shape: (batch_size, embedding_dim)
        seq_lengths = torch.clamp(torch.sum(mask, dim=1), min=1.0)  # shape: (batch_size, 1)
        pooled = sum_embedded / seq_lengths  # shape: (batch_size, embedding_dim)
        
        logits = self.fc(pooled)  # shape: (batch_size, num_classes)
        return logits


class PositionalEncoding(nn.Module):
    """
    Sinusoidal Positional Encoding implemented from scratch.
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, d_model, max_len=100):
        super(PositionalEncoding, self).__init__()
        self.d_model = d_model
        
        # Create constant positional encoding matrix PE
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # Compute div_term
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * -(math.log(10000.0) / d_model))
        
        # Fill even indices with sin, odd indices with cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register buffer so it is moved to GPU/MPS with the model but not trained
        self.register_buffer('pe', pe.unsqueeze(0))  # shape: (1, max_len, d_model)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        seq_len = x.size(1)
        # Add positional encoding to input embeddings
        return x + self.pe[:, :seq_len, :]


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention Layer implemented from scratch.
    Projects input into Q, K, V, computes scaled dot-product attention, 
    and returns both the output representation and the attention maps.
    """
    def __init__(self, d_model, num_heads):
        super(MultiHeadSelfAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # Projections for Q, K, V and Output
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)
        
    def forward(self, x, mask=None):
        # x shape: (batch_size, seq_len, d_model)
        batch_size, seq_len, _ = x.size()
        
        # 1. Project to Q, K, V
        q = self.q_linear(x)  # (batch_size, seq_len, d_model)
        k = self.k_linear(x)  # (batch_size, seq_len, d_model)
        v = self.v_linear(x)  # (batch_size, seq_len, d_model)
        
        # 2. Reshape and transpose for multi-head computation
        # (batch_size, seq_len, num_heads, d_k) -> (batch_size, num_heads, seq_len, d_k)
        q = q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # 3. Scaled Dot-Product Attention
        # scores shape: (batch_size, num_heads, seq_len, seq_len)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Apply padding mask if provided
        if mask is not None:
            # mask shape: (batch_size, 1, 1, seq_len) or similar
            scores = scores.masked_fill(mask == 0, -1e9)
            
        # Get attention weights
        attn_weights = F.softmax(scores, dim=-1)  # (batch_size, num_heads, seq_len, seq_len)
        
        # 4. Multiply with V
        # context shape: (batch_size, num_heads, seq_len, d_k)
        context = torch.matmul(attn_weights, v)
        
        # 5. Concatenate heads and project back
        # Transpose back: (batch_size, seq_len, num_heads, d_k)
        context = context.transpose(1, 2).contiguous()
        # View: (batch_size, seq_len, d_model)
        context = context.view(batch_size, seq_len, self.d_model)
        
        output = self.out_linear(context)  # (batch_size, seq_len, d_model)
        
        return output, attn_weights


class MultiHeadSelfAttentionModel(nn.Module):
    """
    Self-Attention Neural Network Model.
    Architecture: Input -> Embedding -> Positional Encoding -> MultiHeadSelfAttention -> Pooling -> Dense -> Output
    """
    def __init__(self, vocab_size, embedding_dim, num_heads, num_classes):
        super(MultiHeadSelfAttentionModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.pos_encoder = PositionalEncoding(embedding_dim)
        self.attention = MultiHeadSelfAttention(embedding_dim, num_heads)
        self.fc = nn.Linear(embedding_dim, num_classes)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len)
        embedded = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        
        # Add Positional Encoding
        pos_encoded = self.pos_encoder(embedded)  # (batch_size, seq_len, embedding_dim)
        
        # Generate mask for attention (ignore padding tokens)
        # padding mask shape for attention: (batch_size, 1, 1, seq_len)
        mask = (x != 0).float().unsqueeze(1).unsqueeze(2)
        
        # Apply Self-Attention
        attn_output, attn_weights = self.attention(pos_encoded, mask=mask)
        
        # Global Average Pooling (ignoring pads)
        len_mask = (x != 0).float().unsqueeze(-1)  # (batch_size, seq_len, 1)
        masked_output = attn_output * len_mask
        
        sum_output = torch.sum(masked_output, dim=1)  # (batch_size, embedding_dim)
        seq_lengths = torch.clamp(torch.sum(len_mask, dim=1), min=1.0)  # (batch_size, 1)
        pooled = sum_output / seq_lengths  # (batch_size, embedding_dim)
        
        logits = self.fc(pooled)  # (batch_size, num_classes)
        return logits, attn_weights
