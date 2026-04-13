import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def calculate_cosine_similarity(vec1, vec2):
    """
    Calculates the cosine similarity between two vectors.
    Returns a score between -1 and 1, where 1 means identical.
    """
    # reshape to 2D array for sklearn
    vec1 = np.array(vec1).reshape(1, -1)
    vec2 = np.array(vec2).reshape(1, -1)
    return cosine_similarity(vec1, vec2)[0][0]

def vector_math(vec_start, vec_sub, vec_add):
    """
    Performs analogy math: vec_start - vec_sub + vec_add
    Example: king - man + woman
    """
    return np.array(vec_start) - np.array(vec_sub) + np.array(vec_add)
