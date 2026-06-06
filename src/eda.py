import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

# Stopwords list to filter out common words for the word frequency plot
STOPWORDS = set([
    "the", "and", "to", "of", "a", "in", "shall", "be", "this", "or", "for", "any", "by", "with", 
    "agreement", "party", "either", "under", "written", "such", "other", "upon", "or", "as", "is", 
    "are", "will", "from", "each", "all", "its", "contractor", "client", "vendor", "customer", 
    "employee", "employer", "provider", "service", "hereunder", "thereof", "herein", "not", "on", 
    "if", "an", "at", "may", "but", "has", "have", "been", "was", "were", "which", "who", "whom"
])

def run_eda():
    # Load dataset
    csv_path = "data/contract_clauses.csv"
    if not os.path.exists(csv_path):
        print("Dataset not found. Generating data first...")
        from data_generator import generate_dataset
        df = generate_dataset()
        os.makedirs("data", exist_ok=True)
        df.to_csv(csv_path, index=False)
    else:
        df = pd.read_csv(csv_path)

    # 1. Basic Stats
    total_contracts = df["contract_id"].nunique()
    clause_types = df["clause_type"].unique().tolist()
    
    # Calculate contract word lengths
    df["word_count"] = df["text"].apply(lambda x: len(str(x).split()))
    contract_lengths = df.groupby("contract_id")["word_count"].sum()
    
    avg_len = contract_lengths.mean()
    max_len = contract_lengths.max()
    min_len = contract_lengths.min()
    
    print("==================================================")
    print("          CONTRACT DATASET EDA STATISTICS         ")
    print("==================================================")
    print(f"Total Contracts:              {total_contracts}")
    print(f"Clause Types:                 {', '.join(clause_types)}")
    print(f"Average Contract Length:      {avg_len:.1f} words")
    print(f"Longest Contract Length:      {max_len} words")
    print(f"Shortest Contract Length:     {min_len} words")
    print("==================================================")

    # Create static directory for plots
    os.makedirs("static", exist_ok=True)
    
    # Set style
    sns.set_theme(style="darkgrid")
    
    # Visualization 1: Clause Distribution
    plt.figure(figsize=(8, 5))
    clause_counts = df["clause_type"].value_counts()
    sns.barplot(x=clause_counts.index, y=clause_counts.values, palette="viridis")
    plt.title("Clause Type Distribution in Corpus", fontsize=14, fontweight="bold")
    plt.xlabel("Clause Type", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.tight_layout()
    plt.savefig("static/clause_distribution.png", dpi=300)
    plt.close()
    
    # Visualization 2: Word Frequency
    plt.figure(figsize=(10, 5))
    all_words = []
    for text in df["text"]:
        # Clean text
        text = re.sub(r"[^\w\s]", "", str(text).lower())
        words = text.split()
        # Filter stopwords and numeric tokens
        words = [w for w in words if w not in STOPWORDS and not w.isdigit() and len(w) > 2]
        all_words.extend(words)
        
    word_counts = Counter(all_words).most_common(20)
    words_df = pd.DataFrame(word_counts, columns=["Word", "Frequency"])
    
    sns.barplot(x="Frequency", y="Word", data=words_df, palette="plasma")
    plt.title("Top 20 Most Frequent Legal Content Words", fontsize=14, fontweight="bold")
    plt.xlabel("Frequency", fontsize=12)
    plt.ylabel("Word", fontsize=12)
    plt.tight_layout()
    plt.savefig("static/word_frequency.png", dpi=300)
    plt.close()
    
    # Visualization 3: Contract Length Histogram
    plt.figure(figsize=(8, 5))
    sns.histplot(contract_lengths.values, bins=15, kde=True, color="skyblue")
    plt.title("Contract Length Distribution (Total Word Count)", fontsize=14, fontweight="bold")
    plt.xlabel("Contract Length (Words)", fontsize=12)
    plt.ylabel("Number of Contracts", fontsize=12)
    plt.tight_layout()
    plt.savefig("static/contract_length_histogram.png", dpi=300)
    plt.close()
    
    print("Visualizations generated and saved to 'static/' folder:")
    print("  - static/clause_distribution.png")
    print("  - static/word_frequency.png")
    print("  - static/contract_length_histogram.png")
    print("==================================================")
    
    return {
        "total_contracts": total_contracts,
        "clause_types": clause_types,
        "avg_len": avg_len,
        "max_len": max_len,
        "min_len": min_len,
        "clause_counts": clause_counts.to_dict()
    }

if __name__ == "__main__":
    run_eda()
