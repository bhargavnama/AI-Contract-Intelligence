import os
import pickle
import json
import torch
import numpy as np
from text_engineer import TextPreprocessor
from models import MultiHeadSelfAttentionModel

def load_resources():
    # Load metadata
    with open("models/metadata.json", "r") as f:
        meta = json.load(f)
        
    # Load preprocessor
    preprocessor = TextPreprocessor.load("models/preprocessor.pkl")
    
    # Initialize attention model and load weights
    vocab_size = preprocessor.vocab_size
    embedding_dim = meta["embedding_dim"]
    num_heads = meta["num_heads"]
    num_classes = len(meta["label_map"])
    
    model = MultiHeadSelfAttentionModel(vocab_size, embedding_dim, num_heads, num_classes)
    model.load_state_dict(torch.load("models/attention.pth"))
    model.eval()
    
    return preprocessor, model, meta

def run_positional_analysis():
    print("==================================================")
    print("      TASK 6: CLAUSE UNDERSTANDING ANALYSIS       ")
    print("==================================================")
    
    preprocessor, model, meta = load_resources()
    embedding_layer = model.embedding
    pos_encoder = model.pos_encoder
    
    # Contract A and B
    contract_a = "Payment shall be made within 30 days."
    contract_b = "Within 30 days payment shall be made."
    
    # Tokenize
    tokens_a = preprocessor.tokenize(contract_a)
    tokens_b = preprocessor.tokenize(contract_b)
    
    print("Contract A tokens:", tokens_a)
    print("Contract B tokens:", tokens_b)
    
    # Find index of "payment" in both
    idx_a = tokens_a.index("payment")
    idx_b = tokens_b.index("payment")
    print(f"\nWord 'payment' in Contract A is at position: {idx_a}")
    print(f"Word 'payment' in Contract B is at position: {idx_b}")
    
    # Convert to indices (no padding for this raw analysis)
    pre_a = preprocessor.transform([contract_a], max_len=len(tokens_a))
    pre_b = preprocessor.transform([contract_b], max_len=len(tokens_b))
    
    # Get word embeddings
    with torch.no_grad():
        tensor_a = torch.tensor(pre_a, dtype=torch.long)
        tensor_b = torch.tensor(pre_b, dtype=torch.long)
        
        embed_a = embedding_layer(tensor_a)  # (1, len_a, d_model)
        embed_b = embedding_layer(tensor_b)  # (1, len_b, d_model)
        
        # Word representation BEFORE positional encoding
        word_emb_a = embed_a[0, idx_a]
        word_emb_b = embed_b[0, idx_b]
        
        # Word representation AFTER positional encoding
        pe_a = pos_encoder(embed_a)
        pe_b = pos_encoder(embed_b)
        
        word_pe_a = pe_a[0, idx_a]
        word_pe_b = pe_b[0, idx_b]
        
    # Cosine Similarity function
    def cosine_similarity(v1, v2):
        v1_np = v1.cpu().numpy()
        v2_np = v2.cpu().numpy()
        return np.dot(v1_np, v2_np) / (np.linalg.norm(v1_np) * np.linalg.norm(v2_np))
        
    sim_before = cosine_similarity(word_emb_a, word_emb_b)
    sim_after = cosine_similarity(word_pe_a, word_pe_b)
    
    print("\nCosine Similarity of 'payment' representations:")
    print(f"  Before Positional Encoding (Embeddings only): {sim_before:.6f} (Should be 1.000000)")
    print(f"  After Positional Encoding (Incorporate order): {sim_after:.6f} (Should be less than 1.0)")
    
    print("\nJUSTIFICATION / EXPLANATION:")
    print("1. Same Words, Different Order:")
    print("   Both Contract A and Contract B contain exactly the same words. Without positional information,")
    print("   the word 'payment' gets mapped to the same static embedding vector in both sentences.")
    print("2. Different Positional Representations:")
    print("   Transformers process words in parallel and lack an inherent notion of order (unlike RNNs).")
    print("   To solve this, we add a Sinusoidal Positional Encoding vector to the word embeddings.")
    print("   Because 'payment' sits at Position 0 in Contract A but Position 3 in Contract B, it is added to")
    print("   different sinusoidal positional encoding vectors, leading to distinct combined representations.")
    print("   This explains why the cosine similarity drops from 1.0 to a lower value, allowing the model")
    print("   to distinguish sentence structure and meaning (e.g. who is paying whom and when).")
    print("==================================================\n")
    
    return {
        "tokens_a": tokens_a,
        "tokens_b": tokens_b,
        "sim_before": sim_before,
        "sim_after": sim_after
    }

def run_attention_analysis(text="Payment shall be made within 30 days."):
    print("==================================================")
    print("            TASK 7: ATTENTION ANALYSIS            ")
    print("==================================================")
    print(f"Analyzing Clause: '{text}'")
    
    preprocessor, model, meta = load_resources()
    tokens = preprocessor.tokenize(text)
    
    # Pad to max_len used in training
    max_len = meta["max_len"]
    input_indices = preprocessor.transform([text], max_len=max_len)
    
    with torch.no_grad():
        tensor_in = torch.tensor(input_indices, dtype=torch.long)
        _, attn_weights = model(tensor_in)  # shape: (1, num_heads, max_len, max_len)
        
    # We only care about the actual tokens, not the padding tokens
    n_tokens = len(tokens)
    
    # Average attention weights across all heads
    # shape after squeeze: (num_heads, max_len, max_len)
    attn_matrix = attn_weights[0].cpu().numpy()
    avg_attn = np.mean(attn_matrix, axis=0)  # shape: (max_len, max_len)
    
    # Slice to actual token length
    sliced_attn = avg_attn[:n_tokens, :n_tokens]
    
    # Normalize rows of the sliced matrix to sum to 1 (re-normalization for visualization)
    row_sums = sliced_attn.sum(axis=-1, keepdims=True)
    sliced_attn_norm = np.where(row_sums > 0, sliced_attn / row_sums, sliced_attn)
    
    # Find most important words: sum the attention received by each word from all other words
    importance_scores = np.sum(sliced_attn_norm, axis=0)
    
    word_importance = []
    for idx, token in enumerate(tokens):
        word_importance.append((token, importance_scores[idx]))
        
    # Sort by importance
    word_importance = sorted(word_importance, key=lambda x: x[1], reverse=True)
    
    print("\nAttention Scores (relevance received from all tokens):")
    for word, score in word_importance:
        print(f"  {word:<15}: {score:.4f}")
        
    print("\nTop 3 Important Terms in this Clause:")
    for i in range(min(3, len(word_importance))):
        print(f"  {i+1}. {word_importance[i][0].upper()} (score: {word_importance[i][1]:.4f})")
    print("==================================================\n")
    
    return {
        "tokens": tokens,
        "attention_matrix": sliced_attn_norm.tolist(),
        "importance": word_importance
    }

if __name__ == "__main__":
    run_positional_analysis()
    run_attention_analysis()
