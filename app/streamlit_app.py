import os
import sys
import json
import pickle
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch

import streamlit as st

# Add src and parent directories to path to enable direct imports and pickle compatibility
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from text_engineer import TextPreprocessor
from models import MultiHeadSelfAttentionModel, BaselineModel

# Set page configuration FIRST before any other streamlit call
st.set_page_config(
    page_title="AI Contract Intelligence System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom Premium Styling (Dark Theme with Vibrant Accents)
# Hides Streamlit's default sidebar, footer, and adjusts top headers
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    /* Global Page Styling */
    .stApp {
        background-color: #0B0F19;
        font-family: 'Outfit', sans-serif;
        color: #F8FAFC;
    }
    
    /* Hide Default Elements */
    [data-testid="stSidebar"] {
        display: none !important;
    }
    [data-testid="stHeader"] {
        background: rgba(11, 15, 25, 0.8) !important;
        backdrop-filter: blur(10px);
    }
    footer {
        visibility: hidden;
    }
    
    /* Custom Headers & Typography */
    h1, h2, h3, h4 {
        font-family: 'Outfit', sans-serif;
        color: #F8FAFC;
    }
    .main-title {
        background: linear-gradient(135deg, #06B6D4 0%, #8B5CF6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 3rem;
        margin-bottom: 0.5rem;
        text-align: center;
    }
    .subtitle {
        color: #94A3B8;
        font-size: 1.2rem;
        text-align: center;
        margin-bottom: 2.5rem;
    }
    
    /* Custom Card Containers */
    .info-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    .metric-card {
        background: linear-gradient(145deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #06B6D4;
        margin: 5px 0;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    
    /* Dynamic Badges for Clause Classification */
    .badge {
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
        text-align: center;
    }
    .badge-termination { background-color: rgba(239, 68, 68, 0.2); color: #F87171; border: 1px solid #EF4444; }
    .badge-payment { background-color: rgba(16, 185, 129, 0.2); color: #34D399; border: 1px solid #10B981; }
    .badge-confidentiality { background-color: rgba(99, 102, 241, 0.2); color: #818CF8; border: 1px solid #6366F1; }
    .badge-liability { background-color: rgba(245, 158, 11, 0.2); color: #FBBF24; border: 1px solid #F59E0B; }
    .badge-non-compete { background-color: rgba(139, 92, 246, 0.2); color: #A78BFA; border: 1px solid #8B5CF6; }
    .badge-general { background-color: rgba(148, 163, 184, 0.2); color: #CBD5E1; border: 1px solid #94A3B8; }
    
    /* Styled Tab Navigation Overrides */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: #111827;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid #1F2937;
        margin-bottom: 25px;
    }
    .stTabs [data-baseweb="tab"] {
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        font-size: 1rem;
        color: #94A3B8;
        background-color: transparent;
        padding: 10px 20px;
        border-radius: 8px;
        transition: all 0.3s;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #F8FAFC;
        background-color: #1F2937;
    }
    .stTabs [aria-selected="true"] {
        color: #06B6D4 !important;
        background-color: #1E293B !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    /* Streamlit Button Customization */
    div.stButton > button,
    button[data-testid^="baseButton"],
    .stApp button {
        background-color: #1E293B !important;
        color: #E2E8F0 !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        padding: 8px 16px !important;
        font-weight: 600 !important;
        transition: all 0.3s ease !important;
    }
    div.stButton > button:hover,
    button[data-testid^="baseButton"]:hover,
    .stApp button:hover {
        background-color: #0F172A !important;
        color: #06B6D4 !important;
        border-color: #06B6D4 !important;
        box-shadow: 0 0 10px rgba(6, 182, 212, 0.2) !important;
    }
    div.stButton > button:active,
    button[data-testid^="baseButton"]:active,
    .stApp button:active {
        background-color: #0B0F19 !important;
        color: #06B6D4 !important;
        border-color: #06B6D4 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Load resources
@st.cache_resource
def get_model_assets():
    # Load metadata
    with open("models/metadata.json", "r") as f:
        meta = json.load(f)
    
    # Load preprocessor
    preprocessor = TextPreprocessor.load("models/preprocessor.pkl")
    
    vocab_size = preprocessor.vocab_size
    embedding_dim = meta["embedding_dim"]
    num_heads = meta["num_heads"]
    num_classes = len(meta["label_map"])
    
    # Load Self-Attention Model
    attn_model = MultiHeadSelfAttentionModel(vocab_size, embedding_dim, num_heads, num_classes)
    attn_model.load_state_dict(torch.load("models/attention.pth", map_location=torch.device('cpu')))
    attn_model.eval()
    
    # Load Baseline Model
    baseline_model = BaselineModel(vocab_size, embedding_dim, num_classes)
    baseline_model.load_state_dict(torch.load("models/baseline.pth", map_location=torch.device('cpu')))
    baseline_model.eval()
    
    return preprocessor, attn_model, baseline_model, meta

try:
    preprocessor, attn_model, baseline_model, meta = get_model_assets()
    label_map = meta["label_map"]
    inverse_label_map = meta["inverse_label_map"]
    max_len = meta["max_len"]
except Exception as e:
    st.error(f"Error loading model artifacts: {e}. Make sure you ran 'python3 src/train.py' first.")
    st.stop()

# Helper function to get badge class
def get_badge_html(label):
    lbl_lower = label.lower().replace(" ", "-")
    return f'<span class="badge badge-{lbl_lower}">{label}</span>'

# Header section
st.markdown('<div class="main-title">AI Contract Intelligence System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Multi-Head Self-Attention & Sinusoidal Positional Encoding for Deep Legal Clause Analysis</div>', unsafe_allow_html=True)

# Create 4 tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Contract Analysis", 
    "📊 Positional Representation", 
    "📁 Dataset EDA", 
    "🎯 Model Comparison"
])

# ==================== TAB 1: CONTRACT ANALYSIS ====================
with tab1:
    st.markdown("### Clause Classification & Attention Highlight")
    st.markdown("Paste or select a legal clause to classify its type and visualize which terms standard transformer attention weights focused on.")
    
    # Interactive Examples
    st.markdown("**Quick Load Examples:**")
    col_ex1, col_ex2, col_ex3, col_ex4, col_ex5 = st.columns(5)
    
    ex_termination = "This Agreement will terminate automatically and immediately upon the insolvency or bankruptcy of either party."
    ex_payment = "All invoices submitted by the Vendor shall be paid by the Customer within 30 days of receipt of such invoice."
    ex_confidentiality = "Each party agrees to hold all Confidential Information disclosed by the other party in strict confidence."
    ex_liability = "In no event shall either party be liable to the other for any indirect, incidental, or consequential damages."
    ex_non_compete = "During the term of this Agreement and for 12 months thereafter, the Consultant shall not compete with the Client."
    
    selected_clause = ex_payment
    
    if col_ex1.button("Termination Clause", use_container_width=True):
        selected_clause = ex_termination
    if col_ex2.button("Payment Clause", use_container_width=True):
        selected_clause = ex_payment
    if col_ex3.button("Confidentiality Clause", use_container_width=True):
        selected_clause = ex_confidentiality
    if col_ex4.button("Liability Clause", use_container_width=True):
        selected_clause = ex_liability
    if col_ex5.button("Non-Compete Clause", use_container_width=True):
        selected_clause = ex_non_compete
        
    text_input = st.text_area("Contract Text Input:", selected_clause, height=100)
    
    if text_input:
        # Segment into lines/sentences (a mock segment uploader)
        clauses = [s.strip() for s in text_input.split(".") if len(s.strip()) > 5]
        if not clauses:
            clauses = [text_input]
            
        st.markdown("#### Clause Analysis Results:")
        
        # Classification & Attention Computation
        table_rows = []
        for i, clause in enumerate(clauses):
            tokens = preprocessor.tokenize(clause)
            
            # Predict
            indices = preprocessor.transform([clause], max_len=max_len)
            tensor_in = torch.tensor(indices, dtype=torch.long)
            
            with torch.no_grad():
                logits, attn_weights = attn_model(tensor_in)
                pred_idx = torch.argmax(logits, dim=1).item()
                pred_label = inverse_label_map[str(pred_idx)]
                
            badge = get_badge_html(pred_label)
            
            # Save metrics
            table_rows.append({
                "Index": i+1,
                "Clause Text": clause,
                "Predicted Type": badge,
                "tokens": tokens,
                "attn": attn_weights[0].cpu().numpy()
            })
            
        # Display Table
        table_html = (
            "<table style='width:100%; border-collapse: collapse; background-color: #1E293B; border-radius: 8px; overflow: hidden;'>"
            "<thead>"
            "<tr style='background-color: #0F172A; text-align: left; border-bottom: 2px solid #334155;'>"
            "<th style='padding: 12px 16px; color: #94A3B8;'>#</th>"
            "<th style='padding: 12px 16px; color: #94A3B8; width: 70%;'>Clause Segment</th>"
            "<th style='padding: 12px 16px; color: #94A3B8; text-align: center;'>Predicted Category</th>"
            "</tr>"
            "</thead>"
            "<tbody>"
        )
        for r in table_rows:
            table_html += (
                "<tr style='border-bottom: 1px solid #334155;'>"
                f"<td style='padding: 12px 16px;'>{r['Index']}</td>"
                f"<td style='padding: 12px 16px;'>{r['Clause Text']}</td>"
                f"<td style='padding: 12px 16px; text-align: center;'>{r['Predicted Type']}</td>"
                "</tr>"
            )
        table_html += "</tbody></table>"
        st.markdown(table_html, unsafe_allow_html=True)
        
        # Select Segment for visual breakdown
        st.markdown("<br>#### Deep-Dive Visualization", unsafe_allow_html=True)
        selected_idx = st.selectbox(
            "Select a clause index from above to map self-attention and positional properties:", 
            options=[r["Index"] for r in table_rows],
            format_func=lambda x: f"Clause {x}: {clauses[x-1][:60]}..."
        )
        
        row_data = table_rows[selected_idx - 1]
        c_text = row_data["Clause Text"]
        c_tokens = row_data["tokens"]
        c_attn = row_data["attn"]
        
        n_tok = len(c_tokens)
        
        if n_tok == 0:
            st.warning("No tokens found to visualize.")
        else:
            # Average attention weights across all heads
            avg_attn = np.mean(c_attn, axis=0)  # (max_len, max_len)
            sliced_attn = avg_attn[:n_tok, :n_tok]
            
            # Normalize row weights for standard display
            row_sums = sliced_attn.sum(axis=-1, keepdims=True)
            sliced_attn_norm = np.where(row_sums > 0, sliced_attn / row_sums, sliced_attn)
            
            # Token importance scores (total attention received by each word)
            importance = np.sum(sliced_attn_norm, axis=0)
            
            # Map importance to min-max for styling (from 0 to 1)
            min_imp, max_imp = importance.min(), importance.max()
            if max_imp > min_imp:
                norm_importance = (importance - min_imp) / (max_imp - min_imp)
            else:
                norm_importance = np.ones_like(importance)
                
            # Create interactive highlighted word display inside a single HTML block to prevent empty container gaps
            highlight_html = (
                "<div class='info-card'>"
                "<strong style='display:block; margin-bottom:8px;'>Attention Highlighting (Words scaled by self-attention relevance):</strong>"
                "<div style='font-size: 1.25rem; line-height: 2; color: #E2E8F0; padding: 10px 0;'>"
            )
            for idx, token in enumerate(c_tokens):
                # Using Cyan accent RGB (6, 182, 212)
                alpha = norm_importance[idx] * 0.75 + 0.05 # scale to range 0.05 - 0.80
                highlight_html += f'<span style="background-color: rgba(6, 182, 212, {alpha:.2f}); padding: 4px 6px; margin: 0 2px; border-radius: 4px; border-bottom: 2px solid rgba(6, 182, 212, {alpha*1.2:.2f}); font-weight: 500;">{token}</span>'
            highlight_html += "</div></div>"
            st.markdown(highlight_html, unsafe_allow_html=True)
            
            # Side-by-side plot columns
            col_plot1, col_plot2 = st.columns([1.2, 1.0])
            
            with col_plot1:
                st.markdown("**Token-to-Token Attention Matrix Heatmap:**")
                st.markdown("*Shows how much attention each token (row) pays to other tokens (columns) when computing self-attention representations.*")
                
                fig, ax = plt.subplots(figsize=(7, 6), facecolor="#1E293B")
                ax.set_facecolor("#1E293B")
                
                sns.heatmap(
                    sliced_attn_norm, 
                    xticklabels=c_tokens, 
                    yticklabels=c_tokens, 
                    cmap="mako", 
                    annot=True, 
                    fmt=".2f", 
                    cbar=True,
                    ax=ax,
                    annot_kws={"size": 9, "weight": "bold", "color": "#F8FAFC"}
                )
                
                # Style heatmap text elements
                plt.xticks(rotation=45, ha="right", color="#CBD5E1", fontsize=10)
                plt.yticks(color="#CBD5E1", fontsize=10)
                ax.tick_params(colors="#CBD5E1")
                ax.xaxis.label.set_color("#CBD5E1")
                ax.yaxis.label.set_color("#CBD5E1")
                plt.title("Self-Attention Map", color="#F8FAFC", fontsize=12, fontweight="bold", pad=10)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
                
            with col_plot2:
                st.markdown("**Dynamic Positional Encoding Matrix:**")
                st.markdown("*Sinusoidal representations ($PE$) calculated for the length of this clause. These indices represent the sine and cosine wave coordinates added to tokens.*")
                
                # Fetch PE values from model for these positions
                with torch.no_grad():
                    embeds = attn_model.embedding(tensor_in)
                    pe_matrix = attn_model.pos_encoder.pe[0, :n_tok, :].cpu().numpy()  # (n_tok, d_model)
                    
                fig2, ax2 = plt.subplots(figsize=(6, 6), facecolor="#1E293B")
                ax2.set_facecolor("#1E293B")
                
                sns.heatmap(
                    pe_matrix, 
                    yticklabels=[f"Pos {idx}: {tok}" for idx, tok in enumerate(c_tokens)],
                    xticklabels=False, # hide dimension indices for spacing
                    cmap="coolwarm", 
                    cbar=True,
                    ax=ax2
                )
                
                plt.yticks(color="#CBD5E1", fontsize=10)
                ax2.tick_params(colors="#CBD5E1")
                ax2.xaxis.label.set_color("#CBD5E1")
                ax2.yaxis.label.set_color("#CBD5E1")
                plt.xlabel("Embedding Dimensions (64-D)", color="#CBD5E1", fontsize=10)
                plt.title("Positional Encoding Matrix addends", color="#F8FAFC", fontsize=12, fontweight="bold", pad=10)
                plt.tight_layout()
                st.pyplot(fig2)
                plt.close()

# ==================== TAB 2: POSITIONAL REPRESENTATION ====================
with tab2:
    st.markdown("### Order-Aware Clause Representation")
    
    col_desc1, col_desc2 = st.columns([1, 1])
    
    with col_desc1:
        st.markdown(
            r"""
            <div class="info-card">
            <h4>Sinusoidal Positional Encoding from Scratch</h4>
            <p>Because self-attention operations are order-invariant (they look at all tokens globally as a bag-of-words), Transformers must explicitly incorporate positional coordinates. 
            We calculate positional encodings ($PE$) directly from the standard mathematical formulations:</p>
            <p>$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$</p>
            <p>$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$</p>
            <p>This allows the model to learn stable wave-like features for positions across dimensions ($d_{model} = 64$).</p>
            </div>
            """, 
            unsafe_allow_html=True
        )
    
    with col_desc2:
        st.markdown(
            """
            <div class="info-card">
            <h4>Clause Understanding Challenge</h4>
            <p>To demonstrate why positional coordinates are critical, consider these two sentences containing identical words in a different order:</p>
            <ul>
                <li><strong>Contract A:</strong> <code>Payment shall be made within 30 days.</code></li>
                <li><strong>Contract B:</strong> <code>Within 30 days payment shall be made.</code></li>
            </ul>
            <p>If we sum token embeddings without PE, the average vector representation for both clauses is <strong>identical</strong> (similarity = 100%). Adding PE introduces position-specific vectors, allowing the attention layer to compute correct contextual meanings.</p>
            </div>
            """, 
            unsafe_allow_html=True
        )
        
    st.markdown("---")
    
    col_vis1, col_vis2 = st.columns([1.2, 1.0])
    
    with col_vis1:
        st.markdown("#### Full Positional Encoding Map")
        st.markdown("Heatmap of a sinusoidal positional encoding matrix for sequence positions 0 to 39 across embedding dimensions 0 to 63.")
        
        # Calculate full positional encodings for 40 positions
        d_model = meta["embedding_dim"]
        pe = np.zeros((40, d_model))
        for pos in range(40):
            for i in range(0, d_model, 2):
                div_term = math.exp(i * -(math.log(10000.0) / d_model))
                pe[pos, i] = math.sin(pos * div_term)
                pe[pos, i + 1] = math.cos(pos * div_term)
                
        fig3, ax3 = plt.subplots(figsize=(8, 5), facecolor="#1E293B")
        ax3.set_facecolor("#1E293B")
        
        sns.heatmap(pe, cmap="seismic", ax=ax3, cbar=True)
        plt.xlabel("Embedding Dimension Index (0-63)", color="#CBD5E1", fontsize=10)
        plt.ylabel("Position Index (0-39)", color="#CBD5E1", fontsize=10)
        plt.xticks(color="#CBD5E1")
        plt.yticks(color="#CBD5E1")
        ax3.tick_params(colors="#CBD5E1")
        plt.title("Sinusoidal Positional Encoding Heatmap", color="#F8FAFC", fontsize=12, fontweight="bold", pad=10)
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()
        
    with col_vis2:
        st.markdown("#### Live Cosine Similarity Calculation")
        st.markdown("Below we run Contract A and Contract B through our text engineering pipeline. We isolate the token representation for the keyword **'payment'**.")
        
        # Contract definitions
        contract_a = "Payment shall be made within 30 days."
        contract_b = "Within 30 days payment shall be made."
        
        tokens_a = preprocessor.tokenize(contract_a)
        tokens_b = preprocessor.tokenize(contract_b)
        
        idx_a = tokens_a.index("payment")
        idx_b = tokens_b.index("payment")
        
        # Convert to indices
        pre_a = preprocessor.transform([contract_a], max_len=len(tokens_a))
        pre_b = preprocessor.transform([contract_b], max_len=len(tokens_b))
        
        with torch.no_grad():
            tensor_a = torch.tensor(pre_a, dtype=torch.long)
            tensor_b = torch.tensor(pre_b, dtype=torch.long)
            
            # Word embeddings (pre-PE)
            embed_a = attn_model.embedding(tensor_a)
            embed_b = attn_model.embedding(tensor_b)
            
            word_emb_a = embed_a[0, idx_a].cpu().numpy()
            word_emb_b = embed_b[0, idx_b].cpu().numpy()
            
            # Word embeddings + PE
            pe_a = attn_model.pos_encoder(embed_a)
            pe_b = attn_model.pos_encoder(embed_b)
            
            word_pe_a = pe_a[0, idx_a].cpu().numpy()
            word_pe_b = pe_b[0, idx_b].cpu().numpy()
            
        # Compute Cosine Similarities
        sim_before = np.dot(word_emb_a, word_emb_b) / (np.linalg.norm(word_emb_a) * np.linalg.norm(word_emb_b))
        sim_after = np.dot(word_pe_a, word_pe_b) / (np.linalg.norm(word_pe_a) * np.linalg.norm(word_pe_b))
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="metric-card" style="margin-bottom:15px;">
                <div class="metric-label">Similarity BEFORE Positional Encoding (Embeddings Only)</div>
                <div class="metric-value" style="color: #10B981;">{sim_before:.6f}</div>
                <div style="font-size:0.85rem; color:#94A3B8;">Word embeddings map word index to a static lookup vector (identical representation).</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Similarity AFTER Positional Encoding (Positional Addends)</div>
                <div class="metric-value" style="color: #6366F1;">{sim_after:.6f}</div>
                <div style="font-size:0.85rem; color:#94A3B8;">Addition of sinusoidal coordinate vectors makes position-0 representation distinct from position-3 representation.</div>
            </div>
            """,
            unsafe_allow_html=True
        )

# ==================== TAB 3: DATASET EDA ====================
with tab3:
    st.markdown("### Exploratory Data Analysis & Statistics")
    st.markdown("Below are the metrics compiled from our contract corpus database, representing 50 contracts and 479 segmented legal clauses.")
    
    # Render corpus metrics
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    with col_stat1:
        st.markdown('<div class="metric-card"><div class="metric-label">Total Contracts</div><div class="metric-value">50</div><div style="font-size:0.8rem; color:#94A3B8;">Agreements Analyzed</div></div>', unsafe_allow_html=True)
    with col_stat2:
        st.markdown('<div class="metric-card"><div class="metric-label">Average Contract Length</div><div class="metric-value">206.0</div><div style="font-size:0.8rem; color:#94A3B8;">Words per Document</div></div>', unsafe_allow_html=True)
    with col_stat3:
        st.markdown('<div class="metric-card"><div class="metric-label">Shortest Contract</div><div class="metric-value">145</div><div style="font-size:0.8rem; color:#94A3B8;">Minimum Word Count</div></div>', unsafe_allow_html=True)
    with col_stat4:
        st.markdown('<div class="metric-card"><div class="metric-label">Longest Contract</div><div class="metric-value">271</div><div style="font-size:0.8rem; color:#94A3B8;">Maximum Word Count</div></div>', unsafe_allow_html=True)
        
    st.markdown("<br>#### Visualizations", unsafe_allow_html=True)
    
    col_img1, col_img2 = st.columns([1, 1.2])
    with col_img1:
        st.markdown("**Clause Type Distribution:**")
        if os.path.exists("static/clause_distribution.png"):
            st.image("static/clause_distribution.png", use_container_width=True)
        else:
            st.warning("Clause distribution plot not found.")
            
        st.markdown("**Contract Length Histogram:**")
        if os.path.exists("static/contract_length_histogram.png"):
            st.image("static/contract_length_histogram.png", use_container_width=True)
        else:
            st.warning("Contract length histogram not found.")
            
    with col_img2:
        st.markdown("**Top 20 Frequent Legal Terms (Stopwords Filtered):**")
        if os.path.exists("static/word_frequency.png"):
            st.image("static/word_frequency.png", use_container_width=True)
        else:
            st.warning("Word frequency plot not found.")

# ==================== TAB 4: MODEL COMPARISON ====================
with tab4:
    st.markdown("### Neural Network Performance Benchmarks")
    st.markdown("We compare the Baseline Model (Embedding + Global Avg Pooling + Dense) against the Self-Attention Model (Embedding + Positional Encoding + Custom Multi-Head Self-Attention + Global Avg Pooling + Dense) evaluated on the 20% holdout test set.")
    
    # Retrieve performance stats from meta
    baseline_m = meta["metrics"]["baseline"]
    attention_m = meta["metrics"]["attention"]
    
    col_bench1, col_bench2 = st.columns([1, 1])
    
    with col_bench1:
        st.markdown("#### Baseline Model Metrics")
        st.markdown(
            f"""
            <div class="metric-card" style="margin-bottom:12px;">
                <div class="metric-label">Accuracy</div>
                <div class="metric-value" style="color:#F59E0B;">{baseline_m['accuracy'] * 100:.2f}%</div>
            </div>
            <div class="metric-card" style="margin-bottom:12px;">
                <div class="metric-label">Precision</div>
                <div class="metric-value" style="color:#F59E0B;">{baseline_m['precision'] * 100:.2f}%</div>
            </div>
            <div class="metric-card" style="margin-bottom:12px;">
                <div class="metric-label">Recall</div>
                <div class="metric-value" style="color:#F59E0B;">{baseline_m['recall'] * 100:.2f}%</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">F1-Score</div>
                <div class="metric-value" style="color:#F59E0B;">{baseline_m['f1_score'] * 100:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
    with col_bench2:
        st.markdown("#### Self-Attention Model Metrics")
        st.markdown(
            f"""
            <div class="metric-card" style="margin-bottom:12px;">
                <div class="metric-label">Accuracy</div>
                <div class="metric-value" style="color:#10B981;">{attention_m['accuracy'] * 100:.2f}%</div>
            </div>
            <div class="metric-card" style="margin-bottom:12px;">
                <div class="metric-label">Precision</div>
                <div class="metric-value" style="color:#10B981;">{attention_m['precision'] * 100:.2f}%</div>
            </div>
            <div class="metric-card" style="margin-bottom:12px;">
                <div class="metric-label">Recall</div>
                <div class="metric-value" style="color:#10B981;">{attention_m['recall'] * 100:.2f}%</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">F1-Score</div>
                <div class="metric-value" style="color:#10B981;">{attention_m['f1_score'] * 100:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
    st.markdown("<br>#### Mathematical Comparison", unsafe_allow_html=True)
    
    # Plotly or simple matplotlib bar comparison
    metrics_names = ["Accuracy", "Precision", "Recall", "F1 Score"]
    baseline_vals = [baseline_m["accuracy"], baseline_m["precision"], baseline_m["recall"], baseline_m["f1_score"]]
    attention_vals = [attention_m["accuracy"], attention_m["precision"], attention_m["recall"], attention_m["f1_score"]]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    fig4, ax4 = plt.subplots(figsize=(8, 4), facecolor="#1E293B")
    ax4.set_facecolor("#1E293B")
    
    rects1 = ax4.bar(x - width/2, baseline_vals, width, label="Baseline Model", color="#F59E0B")
    rects2 = ax4.bar(x + width/2, attention_vals, width, label="Self-Attention Model", color="#10B981")
    
    ax4.set_ylabel("Score", color="#CBD5E1")
    ax4.set_title("Performance Metrics Comparison", color="#F8FAFC", fontsize=12, fontweight="bold")
    ax4.set_xticks(x)
    ax4.set_xticklabels(metrics_names, color="#CBD5E1")
    ax4.set_ylim(0.8, 1.05) # zoom in to show differences since both have high scores
    ax4.tick_params(colors="#CBD5E1")
    
    # Style legend
    legend = ax4.legend(facecolor="#1E293B", edgecolor="#334155")
    for text in legend.get_texts():
        text.set_color("#F8FAFC")
        
    plt.tight_layout()
    st.pyplot(fig4)
    plt.close()
