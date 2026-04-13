import streamlit as st
from sentence_transformers import SentenceTransformer
import numpy as np
import torch
from utils import vector_math, calculate_cosine_similarity

# Cache the model so it only loads once per session
@st.cache_resource
def load_model():
    # all-MiniLM-L6-v2 is small and fast but powerful enough for our needs.
    return SentenceTransformer('all-MiniLM-L6-v2')

def get_embeddings(words, model):
    """
    Given a list of words, returns a dictionary mapping words to their embeddings.
    """
    embeddings = model.encode(words)
    return {word: emb for word, emb in zip(words, embeddings)}

def find_closest_word(target_vector, word_embeddings_dict, exclude_words=None):
    """
    Finds the closest word in the given dictionary to the target vector.
    Used for evaluating analogies.
    """
    if exclude_words is None:
        exclude_words = set()
    
    best_word = None
    best_score = -2.0
    
    for word, emb in word_embeddings_dict.items():
        if word in exclude_words:
            continue
            
        score = calculate_cosine_similarity(target_vector, emb)
        if score > best_score:
            best_score = score
            best_word = word
            
    return best_word, best_score

def evaluate_analogy(w1, w2, w3, word_embeddings_dict):
    """
    Evaluates w1 - w2 + w3. 
    Returns the closest word from the vocabulary (excluding w1, w2, w3) and its score.
    """
    if not all(w in word_embeddings_dict for w in [w1, w2, w3]):
        return None, None
        
    vec1 = word_embeddings_dict[w1]
    vec2 = word_embeddings_dict[w2]
    vec3 = word_embeddings_dict[w3]
    
    target_vec = vector_math(vec1, vec2, vec3)
    
    return find_closest_word(target_vec, word_embeddings_dict, exclude_words={w1, w2, w3})

def get_attention_data(sentence, model):
    """
    Extracts attention weights and tokens from the underlying transformer model.
    """
    # 1. Tokenize input
    inputs = model.tokenizer(sentence, return_tensors="pt")
    tokens = model.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
    
    # 2. Run model and get attentions
    # model[0] is typically the Transformer module
    with torch.no_grad():
        outputs = model[0].auto_model(**inputs, output_attentions=True)
    
    # attentions is a tuple of (layer_count) tensors of shape (batch, heads, seq, seq)
    attentions = outputs.attentions
    
    # Convert to numpy for easier handling in plotly
    # result shape: (layers, heads, seq, seq)
    attn_matrix = np.stack([a.squeeze(0).cpu().numpy() for a in attentions])
    
    return tokens, attn_matrix
