# 🧠 3D Embedding Visualizer

An interactive educational tool to explore, visualize, and understand how AI models (Transformers) represent meaning in vector space.

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

---

## 🚀 Overview

This application provides a deep-dive into AI embeddings. It transforms words and sentences into high-dimensional vectors and uses dimensionality reduction to bring them into an interactive 3D space. 

It is designed with a **Learning First** philosophy—not just displaying results, but explaining the internal mathematics of Transformers.

---

## ✨ Key Features

### 🌌 3D Semantic Space
- Visualize word relationships in 3D using **Principal Component Analysis (PCA)**.
- **AI Clustering**: Automatic grouping of related words using **K-Means**.

### 🔬 Analysis Tools
- **Cosine Similarity**: Mathematically measure how close two concepts are.
- **Vector Analogies**: Test semantic arithmetic (e.g., *King - Man + Woman ≈ Queen*).
- **Similarity Matrix**: A full heatmap showing the inter-relationships of all input tokens.

### 🤖 Transformer Inner Workings
- **Attention Visualizer**: Peek inside the layers and heads of the `all-MiniLM-L6-v2` model.
- See exactly which words the AI "looks at" to understand context.

### 🇸🇴 Somali Language Support
- Pre-loaded examples and full support for Somali semantic relationships (e.g., *Boqor, Nin, Naag*).

---

## 🏗️ Architecture

```text
User Input → Sentence Transformer (all-MiniLM-L6-v2) → 384D Vector
                               ↓
                   Dimensionality Reduction (PCA)
                               ↓
                    3D Visualization (Plotly)
```

---

## ⚙️ Tech Stack

- **Core**: Python 🐍
- **UI**: Streamlit
- **ML**: Sentence Transformers, PyTorch, Scikit-Learn
- **Visualization**: Plotly, Pandas

---

## 📦 Installation

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd embding-v
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

---

## ▶️ Usage

Start the interactive visualizer:

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 📁 Project Structure

*   `app.py`: The main Streamlit dashboard.
*   `embedding.py`: Logic for model loading, vector generation, and attention extraction.
*   `visualization.py`: 3D scatter plots, K-Means clustering, and heatmaps.
*   `utils.py`: Mathematical helpers (Similarity & Vector arithmetic).
*   `requirements.txt`: Project dependencies.

---

## 👨‍💻 Author

Built with ❤️ by **Omar Tood** 🚀
