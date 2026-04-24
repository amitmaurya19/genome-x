import math
from collections import Counter

import pandas as pd

import config

BASES = ("A", "C", "G", "T")
DINUCLEOTIDES = tuple(f"{left}{right}" for left in BASES for right in BASES)


def normalize_sequence(seq, expected_length=config.SEQUENCE_LENGTH):
    normalized = seq.upper().strip()
    invalid_bases = sorted(set(normalized) - set(BASES))
    if invalid_bases:
        raise ValueError(f"Invalid nucleotide(s): {', '.join(invalid_bases)}")
    if expected_length is not None and len(normalized) != expected_length:
        raise ValueError(f"Expected sequence length {expected_length}, received {len(normalized)}")
    return normalized


def calculate_gc(seq):
    seq = normalize_sequence(seq, expected_length=None)
    return (seq.count("G") + seq.count("C")) / len(seq) * 100 if seq else 0.0


def get_molecular_weight(seq):
    seq = normalize_sequence(seq, expected_length=None)
    weights = {"A": 313.2, "T": 304.2, "G": 329.2, "C": 289.2}
    return sum(weights[base] for base in seq)


def base_fraction(seq, base):
    return seq.count(base) / len(seq) if seq else 0.0


def gc_skew(seq):
    g_count = seq.count("G")
    c_count = seq.count("C")
    denominator = g_count + c_count
    return ((g_count - c_count) / denominator) if denominator else 0.0


def at_skew(seq):
    a_count = seq.count("A")
    t_count = seq.count("T")
    denominator = a_count + t_count
    return ((a_count - t_count) / denominator) if denominator else 0.0


def longest_homopolymer(seq):
    max_run = 0
    current_run = 0
    previous_base = None

    for base in seq:
        if base == previous_base:
            current_run += 1
        else:
            current_run = 1
            previous_base = base
        max_run = max(max_run, current_run)

    return max_run


def shannon_entropy(seq):
    counts = Counter(seq)
    entropy = 0.0
    for count in counts.values():
        probability = count / len(seq)
        entropy -= probability * math.log2(probability)
    return entropy


def dinucleotide_frequencies(seq):
    counts = {dinucleotide: 0.0 for dinucleotide in DINUCLEOTIDES}
    total = max(len(seq) - 1, 1)
    for index in range(len(seq) - 1):
        counts[seq[index:index + 2]] += 1
    return {key: value / total for key, value in counts.items()}


def positional_one_hot(seq):
    encoded = {}
    for index, base in enumerate(seq, start=1):
        for nucleotide in BASES:
            encoded[f"Pos_{index:02d}_{nucleotide}"] = int(base == nucleotide)
    return encoded


def window_gc_features(seq, window_size=5):
    features = {}
    window_id = 1
    for start in range(0, len(seq), window_size):
        window = seq[start:start + window_size]
        features[f"Window_{window_id}_GC"] = calculate_gc(window)
        window_id += 1
    return features


def sequence_to_features(seq):
    seq = normalize_sequence(seq)
    seed_region = seq[10:]
    distal_region = seq[:10]

    features = {
        "GC_Content": calculate_gc(seq),
        "AT_Content": 100 - calculate_gc(seq),
        "Seed_GC_Content": calculate_gc(seed_region),
        "Distal_GC_Content": calculate_gc(distal_region),
        "Molecular_Weight": get_molecular_weight(seq),
        "Shannon_Entropy": shannon_entropy(seq),
        "Longest_Homopolymer": longest_homopolymer(seq),
        "Contains_TTTT": int("TTTT" in seq),
        "Contains_GGGG": int("GGGG" in seq),
        "Starts_With_G": int(seq.startswith("G")),
        "Starts_With_A": int(seq.startswith("A")),
        "Ends_With_G": int(seq.endswith("G")),
        "Ends_With_C": int(seq.endswith("C")),
        "GC_Skew": gc_skew(seq),
        "AT_Skew": at_skew(seq),
        "Purine_Fraction": base_fraction(seq, "A") + base_fraction(seq, "G"),
        "Pyrimidine_Fraction": base_fraction(seq, "C") + base_fraction(seq, "T"),
    }

    for base in BASES:
        features[f"{base}_Fraction"] = base_fraction(seq, base)
        features[f"{base}_Count"] = seq.count(base)

    features.update(window_gc_features(seq))
    features.update({f"Dinuc_{key}": value for key, value in dinucleotide_frequencies(seq).items()})
    features.update(positional_one_hot(seq))
    return features


def encode_sequence(seq_list):
    feature_rows = [sequence_to_features(seq) for seq in seq_list]
    frame = pd.DataFrame(feature_rows)
    return frame.reindex(sorted(frame.columns), axis=1)
