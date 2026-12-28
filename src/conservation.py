import math

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")



def column_entropy(column):
    """Calculate Shannon entropy, ignoring gaps and non-standard amino acids."""
    residues = [
        amino_acid
        for amino_acid in column
        if amino_acid in AMINO_ACIDS
    ]

    if not residues:
        return 0.0

    total = len(residues)
    entropy = 0.0

    for amino_acid in set(residues):
        frequency = residues.count(amino_acid) / total
        entropy -= frequency * math.log2(frequency)

    return entropy



def column_conservation_scores(aligned_sequences, max_gap_fraction=0.5):
    """Calculate conservation scores for each alignment column."""
    if isinstance(aligned_sequences, dict):
        sequences = list(aligned_sequences.values())
    else:
        sequences = list(aligned_sequences)

    if not sequences:
        return []

    alignment_length = len(sequences[0])

    if any(len(sequence) != alignment_length for sequence in sequences):
        raise ValueError("All aligned sequences must have equal length.")

    scores = []

    for position in range(alignment_length):
        column = [sequence[position] for sequence in sequences]

        gap_fraction = column.count("-") / len(sequences)

        if gap_fraction > max_gap_fraction:
            scores.append(None)
        else:
            scores.append(math.log2(20) - column_entropy(column))

    return scores


def conservation_score(aligned_sequences, max_gap_fraction=0.5):
    """Calculate mean conservation across eligible columns."""
    scores = column_conservation_scores(
        aligned_sequences,
        max_gap_fraction
    )

    eligible_scores = [
        score for score in scores if score is not None
    ]

    if not eligible_scores:
        return 0.0

    return sum(eligible_scores) / len(eligible_scores)
