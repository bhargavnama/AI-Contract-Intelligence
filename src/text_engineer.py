import os
import re
import pickle
import numpy as np

class TextPreprocessor:
    """
    Custom Text Preprocessor for AI Contract Intelligence System.
    Handles:
      - Text cleaning (lowercasing, removing special characters)
      - Tokenization (word-level splitting)
      - Vocabulary creation with special tokens (<PAD>=0, <UNK>=1)
      - Sequence padding & truncation to a fixed length
      - OOV (Out-of-Vocabulary) token handling during inference
      
    JUSTIFICATIONS FOR STUDENTS:
    1. Why is Sequence Padding required?
       - Neural network frameworks (like PyTorch and TensorFlow) perform computations using parallel tensor operations.
       - Tensors in a mini-batch must have uniform dimensions (e.g., shape of (batch_size, sequence_length)).
       - Since legal clauses naturally vary in length, we must pad shorter sequences with a placeholder token (<PAD>) 
         and truncate longer sequences to a fixed 'max_len'. This ensures efficient matrix multiplication on hardware.
         
    2. Why does Vocabulary Size matter?
       - The vocabulary size determines the dimensions of the model's Embedding Layer weight matrix (vocab_size * embedding_dim).
       - A very large vocabulary captures rare legal terms and reduces OOV rate, but it significantly increases model size,
         memory footprint, and risk of overfitting (as rare words won't get enough training updates).
       - A very small vocabulary is memory-efficient and faster to train, but it will map many meaningful legal terms 
         to the <UNK> token, causing the model to lose critical context.
    """
    def __init__(self, max_vocab_size=5000):
        self.max_vocab_size = max_vocab_size
        self.word2idx = {"<PAD>": 0, "<UNK>": 1}
        self.idx2word = {0: "<PAD>", 1: "<UNK>"}
        self.vocab_size = 2
        
    def clean_text(self, text):
        # Lowercase, remove special characters and punctuation except spaces
        text = str(text).lower().strip()
        text = re.sub(r"[^\w\s\-\$]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text

    def tokenize(self, text):
        cleaned = self.clean_text(text)
        return cleaned.split()

    def fit(self, texts):
        word_counts = {}
        for text in texts:
            tokens = self.tokenize(text)
            for token in tokens:
                word_counts[token] = word_counts.get(token, 0) + 1
                
        # Sort words by frequency
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Limit vocabulary to max_vocab_size
        num_to_add = min(self.max_vocab_size - 2, len(sorted_words))
        for i in range(num_to_add):
            word, _ = sorted_words[i]
            if word not in self.word2idx:
                self.word2idx[word] = self.vocab_size
                self.idx2word[self.vocab_size] = word
                self.vocab_size += 1
                
        print(f"Vocabulary built with {self.vocab_size} unique tokens (Max: {self.max_vocab_size}).")
        return self

    def transform(self, texts, max_len=40):
        sequences = []
        for text in texts:
            tokens = self.tokenize(text)
            # Map tokens to indices, handle OOV with <UNK> (index 1)
            idx_seq = [self.word2idx.get(t, 1) for t in tokens]
            
            # Pad or truncate
            if len(idx_seq) < max_len:
                # Pad with 0s at the end (Post-padding)
                idx_seq = idx_seq + [0] * (max_len - len(idx_seq))
            else:
                # Truncate
                idx_seq = idx_seq[:max_len]
                
            sequences.append(idx_seq)
            
        return np.array(sequences)

    def inverse_transform(self, sequence):
        # Convert list of indices back to list of words
        return [self.idx2word.get(idx, "<UNK>") for idx in sequence]

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"TextPreprocessor saved to '{path}'.")

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            preprocessor = pickle.load(f)
        print(f"TextPreprocessor loaded from '{path}'.")
        return preprocessor

if __name__ == "__main__":
    # Test preprocessor
    test_texts = [
        "Payment shall be made within 30 days.",
        "Either party may terminate this agreement."
    ]
    preprocessor = TextPreprocessor(max_vocab_size=100)
    preprocessor.fit(test_texts)
    
    seqs = preprocessor.transform(test_texts, max_len=8)
    print("Encoded sequences:\n", seqs)
    
    decoded = preprocessor.inverse_transform(seqs[0])
    print("Decoded sequence 1:\n", decoded)
