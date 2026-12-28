
def needleman_wunsch(sequence1, sequence2, match=2, mismatch=-1, gap=-2):
    """Perform global pairwise alignment using Needleman-Wunsch."""
    rows = len(sequence1) + 1
    cols = len(sequence2) + 1

    score = [[0] * cols for _ in range(rows)]
    traceback = [[None] * cols for _ in range(rows)]

    for i in range(1, rows):
        score[i][0] = i * gap
        traceback[i][0] = "up"

    for j in range(1, cols):
        score[0][j] = j * gap
        traceback[0][j] = "left"

    for i in range(1, rows):
        for j in range(1, cols):
            diagonal = score[i - 1][j - 1] + (
                match if sequence1[i - 1] == sequence2[j - 1] else mismatch
            )
            up = score[i - 1][j] + gap
            left = score[i][j - 1] + gap

            best = max(diagonal, up, left)
            score[i][j] = best

            if best == diagonal:
                traceback[i][j] = "diagonal"
            elif best == up:
                traceback[i][j] = "up"
            else:
                traceback[i][j] = "left"

    aligned1 = []
    aligned2 = []
    i = len(sequence1)
    j = len(sequence2)

    while i > 0 or j > 0:
        direction = traceback[i][j]

        if direction == "diagonal":
            aligned1.append(sequence1[i - 1])
            aligned2.append(sequence2[j - 1])
            i -= 1
            j -= 1
        elif direction == "up":
            aligned1.append(sequence1[i - 1])
            aligned2.append("-")
            i -= 1
        else:
            aligned1.append("-")
            aligned2.append(sequence2[j - 1])
            j -= 1

    return "".join(reversed(aligned1)), "".join(reversed(aligned2)), score[-1][-1]


def sp_score(aligned_sequences, match=2, mismatch=-1, gap=-2):
    """Calculate the sum-of-pairs score for aligned sequences."""
    if isinstance(aligned_sequences, dict):
        sequences = list(aligned_sequences.values())
    else:
        sequences = list(aligned_sequences)

    if not sequences:
        return 0

    total = 0

    for column in zip(*sequences):
        for i in range(len(column)):
            for j in range(i + 1, len(column)):
                a, b = column[i], column[j]

                if a == "-" and b == "-":
                    continue
                elif a == "-" or b == "-":
                    total += gap
                elif a == b:
                    total += match
                else:
                    total += mismatch

    return total


def center_star_msa(sequences):
    """Perform Centre-Star multiple sequence alignment."""
    if not sequences:
        return {}

    names = list(sequences.keys())
    sequence_list = list(sequences.values())

    if len(sequence_list) == 1:
        return {names[0]: sequence_list[0]}

    # Find the centre sequence with the highest total pairwise score.
    total_scores = [0] * len(sequence_list)

    for i in range(len(sequence_list)):
        for j in range(len(sequence_list)):
            if i != j:
                _, _, score = needleman_wunsch(
                    sequence_list[i], sequence_list[j]
                )
                total_scores[i] += score

    centre_index = total_scores.index(max(total_scores))
    centre_sequence = sequence_list[centre_index]

    # Align every sequence against the centre sequence.
    pairwise_alignments = []

    for sequence in sequence_list:
        aligned_centre, aligned_sequence, _ = needleman_wunsch(
            centre_sequence, sequence
        )
        pairwise_alignments.append((aligned_centre, aligned_sequence))

    # Find the maximum number of inserted characters at each centre position.
    insertions = [[] for _ in range(len(centre_sequence) + 1)]

    for aligned_centre, aligned_sequence in pairwise_alignments:
        position = 0

        for centre_char, sequence_char in zip(
            aligned_centre, aligned_sequence
        ):
            if centre_char == "-":
                insertions[position].append(sequence_char)
            else:
                position += 1

    # Determine the required insertion width at each position.
    insertion_widths = [0] * (len(centre_sequence) + 1)

    for aligned_centre, aligned_sequence in pairwise_alignments:
        position = 0
        counts = [0] * (len(centre_sequence) + 1)

        for centre_char, sequence_char in zip(
            aligned_centre, aligned_sequence
        ):
            if centre_char == "-":
                counts[position] += 1
            else:
                position += 1

        for i, count in enumerate(counts):
            insertion_widths[i] = max(insertion_widths[i], count)

    # Build the final multiple sequence alignment.
    result = {}

    for name, (aligned_centre, aligned_sequence) in zip(
        names, pairwise_alignments
    ):
        aligned_parts = []
        position = 0
        insertion_buffer = [""] * (len(centre_sequence) + 1)

        for centre_char, sequence_char in zip(
            aligned_centre, aligned_sequence
        ):
            if centre_char == "-":
                insertion_buffer[position] += sequence_char
            else:
                position += 1

        for i in range(len(centre_sequence) + 1):
            aligned_parts.append(
                insertion_buffer[i].ljust(insertion_widths[i], "-")
            )

            if i < len(centre_sequence):
                aligned_parts.append(
                    aligned_sequence[
                        next(
                            (
                                k for k, char in enumerate(aligned_centre)
                                if char != "-" and
                                sum(1 for c in aligned_centre[:k + 1]
                                    if c != "-") == i + 1
                            ),
                            0
                        )
                    ]
                )

        result[name] = "".join(aligned_parts)

    return result
