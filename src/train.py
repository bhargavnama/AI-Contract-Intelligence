import os
import json
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from text_engineer import TextPreprocessor
from models import BaselineModel, MultiHeadSelfAttentionModel

# Hyperparameters
EMBEDDING_DIM = 64
NUM_HEADS = 4
MAX_LEN = 40
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.001
RANDOM_STATE = 42

def train_and_evaluate():
    # 1. Load data
    csv_path = "data/contract_clauses.csv"
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}. Please run src/data_generator.py first.")
        
    df = pd.read_csv(csv_path)
    
    # Map label names to integers
    label_map = {label: idx for idx, label in enumerate(df["clause_type"].unique())}
    inverse_label_map = {idx: label for label, idx in label_map.items()}
    num_classes = len(label_map)
    
    df["label"] = df["clause_type"].map(label_map)
    
    texts = df["text"].tolist()
    labels = df["label"].tolist()
    
    # 2. Text Engineering / Preprocessing
    preprocessor = TextPreprocessor(max_vocab_size=2000)
    preprocessor.fit(texts)
    
    X = preprocessor.transform(texts, max_len=MAX_LEN)
    y = np.array(labels)
    
    # Split train/test (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    
    # Create PyTorch datasets & dataloaders
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.long), torch.tensor(y_train, dtype=torch.long))
    test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.long), torch.tensor(y_test, dtype=torch.long))
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # Device configuration
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    
    vocab_size = preprocessor.vocab_size
    
    # 3. Initialize Models
    baseline_model = BaselineModel(vocab_size, EMBEDDING_DIM, num_classes).to(device)
    attention_model = MultiHeadSelfAttentionModel(vocab_size, EMBEDDING_DIM, NUM_HEADS, num_classes).to(device)
    
    # 4. Train function
    def train_model(model, train_loader, epochs, is_attention=False):
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        criterion = nn.CrossEntropyLoss()
        model.train()
        
        for epoch in range(1, epochs + 1):
            total_loss = 0
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                optimizer.zero_grad()
                
                if is_attention:
                    outputs, _ = model(batch_x)
                else:
                    outputs = model(batch_x)
                    
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                
            # print(f"Epoch {epoch}/{epochs} | Loss: {total_loss / len(train_loader):.4f}")
        return model

    # 5. Evaluate function
    def evaluate_model(model, test_loader, is_attention=False):
        model.eval()
        all_preds = []
        all_y = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(device)
                if is_attention:
                    outputs, _ = model(batch_x)
                else:
                    outputs = model(batch_x)
                
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_y.extend(batch_y.numpy())
                
        acc = accuracy_score(all_y, all_preds)
        prec, rec, f1, _ = precision_recall_fscore_support(all_y, all_preds, average='weighted')
        return {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1
        }

    # Train Baseline Model
    print("\nTraining Baseline Model...")
    baseline_model = train_model(baseline_model, train_loader, EPOCHS, is_attention=False)
    baseline_metrics = evaluate_model(baseline_model, test_loader, is_attention=False)
    print("Baseline Metrics:", baseline_metrics)
    
    # Train Attention Model
    print("\nTraining Self-Attention Model...")
    attention_model = train_model(attention_model, train_loader, EPOCHS, is_attention=True)
    attention_metrics = evaluate_model(attention_model, test_loader, is_attention=True)
    print("Attention Metrics:", attention_metrics)
    
    # Save checkpoints & metrics
    os.makedirs("models", exist_ok=True)
    torch.save(baseline_model.state_dict(), "models/baseline.pth")
    torch.save(attention_model.state_dict(), "models/attention.pth")
    preprocessor.save("models/preprocessor.pkl")
    
    # Save metadata for UI consumption
    metadata = {
        "label_map": label_map,
        "inverse_label_map": inverse_label_map,
        "max_len": MAX_LEN,
        "embedding_dim": EMBEDDING_DIM,
        "num_heads": NUM_HEADS,
        "metrics": {
            "baseline": baseline_metrics,
            "attention": attention_metrics
        }
    }
    
    with open("models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
        
    print("\nTraining process completed. Checkpoints and metadata.json written successfully.")

if __name__ == "__main__":
    train_and_evaluate()
