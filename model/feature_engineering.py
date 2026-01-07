import numpy as np
import pandas as pd

def calculate_gc(seq):
    """Calculates GC Content %"""
    return (seq.count("G") + seq.count("C")) / len(seq) * 100

def get_molecular_weight(seq):
    """Approximates molecular weight."""
    weights = {'A': 313.2 , 'T': 304.2, 'G': 329.2, 'C': 289.2}
    return sum(weights.get(base, 0) for base in seq)

def encode_sequence(seq_list):
    """
    Converts DNA strings into Numerical Feature Vectors.
    - One-Hot Encoding for positions
    - Biological Features (GC, Mol Weight) appended
    """
    features = []
    
    for seq in seq_list:

        gc = calculate_gc(seq)
        mw = get_molecular_weight(seq)
        mapping = {'A':1, 'T':2, 'G':3, 'C':4}
        numerical_seq = [mapping.get(base, 0) for base in seq]
        
        vector = [gc, mw] + numerical_seq
        features.append(vector)
        
    cols = ['GC_Content', 'Mol_Weight'] + [f"Pos_{i+1}" for i in range(20)]
    return pd.DataFrame(features, columns=cols)