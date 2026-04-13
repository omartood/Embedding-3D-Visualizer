import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import plotly.graph_objects as go
import plotly.express as px

def reduce_dimensions(embeddings_dict, n_components=3):
    """
    Reduces the high-dimensional embeddings to a lower dimension (e.g., 3D) using PCA.
    Returns a dictionary of word to its reduced embedding.
    """
    words = list(embeddings_dict.keys())
    vectors = np.array(list(embeddings_dict.values()))
    
    # If we have less words than n_components, PCA will fail. Handle that case.
    if len(words) < n_components:
        # Pad with zeros if necessary or dynamically adjust n_components
        n_components = len(words)
        
    pca = PCA(n_components=n_components)
    reduced_vectors = pca.fit_transform(vectors)
    
    # ensure it's always 3D by padding with zeros if n_components was updated
    if n_components < 3:
        padding = np.zeros((len(words), 3 - n_components))
        reduced_vectors = np.hstack((reduced_vectors, padding))
        
    return {word: vec for word, vec in zip(words, reduced_vectors)}

def perform_clustering(embeddings_dict, n_clusters=3):
    """
    Groups words into clusters using K-Means.
    Returns a dictionary mapping words to their cluster labels.
    """
    words = list(embeddings_dict.keys())
    vectors = np.array(list(embeddings_dict.values()))
    
    # Check if we have enough points for the requested number of clusters
    n_samples = len(words)
    actual_clusters = min(n_clusters, n_samples)
    
    if actual_clusters < 1:
        return {word: 0 for word in words}
        
    kmeans = KMeans(n_clusters=actual_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(vectors)
    
    return {word: label for word, label in zip(words, labels)}

def plot_similarity_heatmap(words, embeddings_dict):
    """
    Creates a heatmap showing the similarity between all pairs of words.
    """
    ordered_words = [w for w in words if w in embeddings_dict]
    vectors = np.array([embeddings_dict[w] for w in ordered_words])
    
    # Calculate full similarity matrix
    sim_matrix = cosine_similarity(vectors)
    
    fig = px.imshow(
        sim_matrix,
        labels=dict(x="Word", y="Word", color="Similarity"),
        x=ordered_words,
        y=ordered_words,
        color_continuous_scale='Viridis',
        zmin=0, zmax=1
    )
    
    fig.update_layout(
        title="Word Similarity Heatmap",
        margin=dict(l=0, r=0, b=0, t=40)
    )
    
    return fig

def plot_attention_heatmap(tokens, attention_matrix, title="Transformer Attention"):
    """
    Plots a heatmap for a specific attention head/layer.
    """
    fig = px.imshow(
        attention_matrix,
        labels=dict(x="Key (Attended To)", y="Query (Attending Word)", color="Weight"),
        x=tokens,
        y=tokens,
        color_continuous_scale='Magma', # Magma looks "techy" and clear for attention
        zmin=0, zmax=1
    )
    
    fig.update_layout(
        title=title,
        margin=dict(l=0, r=0, b=0, t=40)
    )
    
    return fig

def plot_3d_embeddings(words, reduced_embeddings_dict, cluster_labels_dict=None):
    """
    Given reduced 3D embeddings and optional cluster labels, returns a Plotly 3D scatter plot.
    """
    x, y, z = [], [], []
    
    # Always keep words and vectors aligned
    ordered_words = [w for w in words if w in reduced_embeddings_dict]
    
    for w in ordered_words:
        vec = reduced_embeddings_dict[w]
        x.append(vec[0])
        y.append(vec[1])
        z.append(vec[2])
        
    # Define colors based on clusters if available, else use a simple range
    if cluster_labels_dict:
        colors = [cluster_labels_dict[w] for w in ordered_words]
        color_title = "Cluster ID"
    else:
        colors = np.arange(len(ordered_words))
        color_title = "Word Index"
        
    fig = go.Figure(data=[go.Scatter3d(
        x=x,
        y=y,
        z=z,
        mode='markers+text',
        text=ordered_words,
        textposition='top center',
        marker=dict(
            size=8,
            color=colors,
            colorscale='Viridis',
            opacity=0.8,
            colorbar=dict(title=color_title)
        )
    )])
    
    # Update layout for a better visual experience
    fig.update_layout(
        title="3D Embedding Space",
        scene=dict(
            xaxis_title="PCA X",
            yaxis_title="PCA Y",
            zaxis_title="PCA Z"
        ),
        margin=dict(l=0, r=0, b=0, t=40)
    )
    
    return fig
