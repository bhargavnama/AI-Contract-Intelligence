# AI Contract Intelligence System

An end-to-end Natural Language Processing (NLP) system designed to analyze legal contracts, classify clauses, and visualize transformer self-attention and positional representation characteristics. Implemented in **PyTorch** with a custom-themed, interactive **Streamlit** dashboard.

---

## Systems Architecture

The system consists of two primary models: a bag-of-words styled Baseline Model and an order-aware Multi-Head Self-Attention Model.

### 1. Baseline Model Architecture
```
Token Indices (Input)
      ↓
[Embedding Layer]
      ↓
[Global Average Pooling]
      ↓
[Dense (Linear) Layer]
      ↓
Clause Probabilities (Output)
```

### 2. Multi-Head Self-Attention Architecture
```
Token Indices (Input)
      ↓
[Embedding Layer] + [Sinusoidal Positional Encoding]
      ↓
[Multi-Head Self-Attention Layer] (Projects Q, K, V; returns Context & Attention Weights)
      ↓
[Global Average Pooling]
      ↓
[Dense (Linear) Layer]
      ↓
Clause Probabilities (Output)
```

---

## Mathematical Formulations

### 1. Sinusoidal Positional Encoding (Task 5)
Because standard self-attention is permutation-invariant, positional coordinates must be explicitly added to token embeddings:

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$
$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

where $pos$ is the token position in the sequence, $i$ is the embedding dimension index, and $d_{model}$ is the total embedding dimension ($64$ in our implementation).

### 2. Multi-Head Self-Attention (Task 4)
Input embeddings $X \in \mathbb{R}^{B \times L \times D}$ are projected into Queries ($Q$), Keys ($K$), and Values ($V$):

$$Q = X W_q, \quad K = X W_k, \quad V = X W_v$$

For each head $h \in \{1, \dots, H\}$, the head-specific projections $Q_h, K_h, V_h \in \mathbb{R}^{B \times L \times d_k}$ (where $d_k = D / H$) undergo scaled dot-product attention:

$$\text{Attention}(Q_h, K_h, V_h) = \text{softmax}\left(\frac{Q_h K_h^T}{\sqrt{d_k}}\right) V_h$$

The outputs of all heads are concatenated and projected to the final representation space:

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_H) W_o$$

---

## Tasks Breakdown

- **Task 1: Dataset Investigation (EDA):** Synthetic contract corpus generator creating 50 contracts (~500 clauses) across 5 categories + General. Generates and saves clause distribution, word frequency, and contract length plots.
- **Task 2: Text Engineering:** Standard preprocessor class managing lowercase conversion, punctuation filtering, vocabulary building with `<PAD>` and `<UNK>` indices, padding, and out-of-vocabulary mapping.
- **Task 3: Baseline Model:** Global average embedding pooling network evaluated on Accuracy, Precision, Recall, and F1-score.
- **Task 4: Self-Attention Model:** Custom PyTorch multi-head self-attention networks mapped with classification layers.
- **Task 5: Positional Encoding:** Sinusoidal PE coordinates built from scratch and visualized.
- **Task 6: Clause Understanding Analysis:** Verifies sequence order differentiation by calculating cosine similarities of keyword representations in Contract A and Contract B.
- **Task 7: Attention Analysis:** Extracts and displays average attention scores to determine the most important content terms.
- **Task 8: Streamlit Dashboard:** Custom styled, dark-contrast, top-tabbed Streamlit application implementing uploader, live classification, word attention highlighter, attention maps, and positional heatmaps.

---

## Installation & Usage

### 1. Requirements
Ensure the following packages are installed:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn torch streamlit
```

### 2. Generate Dataset & Run EDA
Generate the synthetic contract clauses dataset and output Exploratory Data Analysis metrics and figures:
```bash
python3 src/data_generator.py
python3 src/eda.py
```
This saves the corpus CSV to `data/contract_clauses.csv` and visualization figures to `static/`.

### 3. Train the Models
Train both the Baseline and Self-Attention models:
```bash
python3 src/train.py
```
This trains the models for 15 epochs, prints the comparative test-set performance metrics, and serializes checkpoint assets and parameters to `models/`.

### 4. Run Positional & Attention Analysis (CLI)
Examine positional representation similarities and token attention scores via CLI:
```bash
python3 src/analysis.py
```

### 5. Launch the Dashboard
Run the Streamlit web server to launch the interactive UI:
```bash
streamlit run app/streamlit_app.py
```
Open the provided URL (typically `http://localhost:8501`) in your browser. Navigating through the top tabs lets you perform real-time contract inspections, analyze sequence similarities, view corpus metadata, and compare neural network metrics.
