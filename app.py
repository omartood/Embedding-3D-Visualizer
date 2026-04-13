import streamlit as st
import numpy as np

from embedding import load_model, get_embeddings, evaluate_analogy, get_attention_data
from visualization import reduce_dimensions, plot_3d_embeddings, perform_clustering, plot_similarity_heatmap, plot_attention_heatmap
from utils import calculate_cosine_similarity

# Configure the Streamlit app
st.set_page_config(
    page_title="3D Embedding Visualizer",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 3D Embedding space Visualizer")
st.markdown("Understand how AI represents meaning using embeddings, visualized in interactive 3D space! 🇸🇴")

# --- CUSTOM CSS FOR PREMIUM LOOK ---
st.markdown("""
<style>
    /* Main background and glassmorphism */
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.8) !important;
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Card-like containers for tabs */
    div[data-testid="stExpander"], .stTabs {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 15px;
        padding: 20px;
    }
    
    /* Metrics styling */
    div[data-testid="stMetricValue"] {
        color: #38bdf8 !important;
        font-weight: 800;
    }
    
    /* Title and Header fonts */
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif;
        background: linear-gradient(90deg, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
</style>
""", unsafe_allow_html=True)

# Load model (cached)
with st.spinner("Loading Embedding Model. This takes a moment on first launch..."):
    model = load_model()

# ==========================================
# 1. User Input Section
# ==========================================
st.sidebar.header("Input Words")

default_words = (
    "king, queen, man, woman, "   # Classic English example
    "boqor, boqorad, nin, naag, " # Somali equivalent! rule #8
    "apple, car, laptop"          # Random distinct things
)

user_input = st.sidebar.text_area(
    "Enter words (comma-separated):",
    value=default_words,
    height=120,
    key="word_input_area"
)

# --- SOMALI & ENGLISH PRESETS ---
st.sidebar.markdown("### 🇸🇴 Somali Presets")
col1, col2 = st.sidebar.columns(2)

presets = {
    "Magaalooyinka 🏙️": "Muqdisho, Hargeysa, Garowe, Boosaaso, Kismaayo, Baydhabo, Jabuuti",
    "Xoolaha 🐪": "Geel, Lo' , Ari, Idaha, Faras, Dameer, Libaax",
    "Qoyska 👨‍👩‍👧": "Aabbo, Hooyo, Walaal, Wiil, Gabar, Ayeeyo, Awow",
    "English Basics 🇬🇧": "apple, orange, banana, car, truck, bike, plane",
    "Royalty 👑": "king, queen, prince, princess, throne, palace",
    "Feelings 😊": "happy, sad, angry, excited, tired, surprised"
}

# Row 1
if col1.button("Magaalooyinka"):
    st.session_state.word_input_area = presets["Magaalooyinka 🏙️"]
    st.rerun()
if col2.button("Xoolaha"):
    st.session_state.word_input_area = presets["Xoolaha 🐪"]
    st.rerun()

# Row 2
col3, col4 = st.sidebar.columns(2)
if col3.button("Qoyska"):
    st.session_state.word_input_area = presets["Qoyska 👨‍👩‍👧"]
    st.rerun()
if col4.button("Royalty"):
    st.session_state.word_input_area = presets["Royalty 👑"]
    st.rerun()

# Update user_input if preset was clicked
if "word_input_area" in st.session_state:
    user_input = st.session_state.word_input_area

# New Clustering Control
n_clusters = st.sidebar.slider(
    "Number of AI Clusters",
    min_value=1,
    max_value=min(10, len(default_words.split(","))),
    value=3,
    help="How many groups should the AI try to find?"
)

# Parse words
words = [w.strip() for w in user_input.split(",") if w.strip()]
# Remove duplicates while preserving order
words = list(dict.fromkeys(words))

if not words:
    st.warning("Please enter some words to visualize.")
    st.stop()
    
# ==========================================
# 2. Embedding + Visualization
# ==========================================
st.header("🌌 3D Semantic Space")

with st.spinner("Computing Embeddings..."):
    # Get high-dimensional embeddings
    word_embeddings_dict = get_embeddings(words, model)

with st.spinner("Reducing Dimensions (PCA)..."):
    # Reduce to 3D for plotting
    reduced_embeddings_dict = reduce_dimensions(word_embeddings_dict, n_components=3)

with st.spinner("Groupings words (Clustering)..."):
    # Group words using K-Means
    cluster_labels_dict = perform_clustering(word_embeddings_dict, n_clusters=n_clusters)

# Plot and render
fig = plot_3d_embeddings(words, reduced_embeddings_dict, cluster_labels_dict=cluster_labels_dict)
st.plotly_chart(fig, use_container_width=True)

# ==========================================
# 3. Explore & Analyze Tools
# ==========================================
st.header("🔬 Analysis Tools")

tab1, tab2, tab3, tab4 = st.tabs([
    "Similarity Scoring", 
    "Vector Analogies", 
    "Similarity Heatmap",
    "Transformer Attention 🤖"
])

with tab1:
    st.subheader("Cosine Similarity")
    st.markdown("Cosine similarity measures how close two meanings are (1 = identical, 0 = unrelated, -1 = opposite).")
    
    col1, col2 = st.columns(2)
    with col1:
        w1 = st.selectbox("First word", words, key="sim_w1")
    with col2:
        w2 = st.selectbox("Second word", words, key="sim_w2")
        
    if w1 and w2:
        sim_score = calculate_cosine_similarity(word_embeddings_dict[w1], word_embeddings_dict[w2])
        st.metric(label=f"Similarity: {w1} ↔ {w2}", value=f"{sim_score:.4f}")

with tab2:
    st.subheader("Semantic Arithmetic (Analogies)")
    st.markdown("Test the famous formula: **Word 1 - Word 2 + Word 3 ≈ ?**")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        a_w1 = st.selectbox("Word 1 (e.g. king)", words, key="ana_w1", index=0)
    with col2:
        a_w2 = st.selectbox("minus Word 2 (e.g. man)", words, key="ana_w2", index=2)
    with col3:
        a_w3 = st.selectbox("plus Word 3 (e.g. woman)", words, key="ana_w3", index=3)
        
    if st.button("Evaluate Analogy"):
        closest_word, score = evaluate_analogy(a_w1, a_w2, a_w3, word_embeddings_dict)
        
        if closest_word:
            st.success(f"**{a_w1}** - **{a_w2}** + **{a_w3}** ≈ **{closest_word}** (Score: {score:.4f})")

with tab3:
    st.subheader("Similarity Matrix")
    st.markdown("This heatmap shows how every word in your list relates to every other word.")
    heatmap_fig = plot_similarity_heatmap(words, word_embeddings_dict)
    st.plotly_chart(heatmap_fig, use_container_width=True)

with tab4:
    st.subheader("Transformer Inner Workings")
    st.markdown("""
    This tab visualizes the **Attention Mechanism**. It shows which words the AI model 'looks at' 
    to understand context. 
    """)
    
    attn_sentence = st.text_input("Enter a sentence to visualize attention:", "The cat sat on the mat.")
    
    if attn_sentence:
        tokens, attn_matrix = get_attention_data(attn_sentence, model)
        
        col1, col2 = st.columns(2)
        with col1:
            layer_idx = st.slider("Select Layer", 0, attn_matrix.shape[0]-1, 0, help="Transformer models have many layers.")
        with col2:
            head_idx = st.slider("Select Head", 0, attn_matrix.shape[1]-1, 0, help="Each layer has multiple 'attention heads'.")
            
        st.markdown(f"Displaying **Layer {layer_idx}**, **Head {head_idx}**:")
        
        # Display Heatmap
        attn_fig = plot_attention_heatmap(
            tokens, 
            attn_matrix[layer_idx, head_idx], 
            title=f"Attention: {attn_sentence}"
        )
        st.plotly_chart(attn_fig, use_container_width=True)
        
        with st.expander("What am I looking at?"):
            st.markdown("""
            * **X-axis**: The words being 'attended to'.
            * **Y-axis**: The words doing the 'attending'.
            * **Brightness**: Higher brightness means the AI is strongly connecting those two words.
            * *Special tokens*: `[CLS]` (start of sentence) and `[SEP]` (end of sentence) are used by the AI to aggregate global meaning.
            """)
            
st.sidebar.markdown("---")
st.sidebar.caption("Built to learn embeddings step-by-step.")
