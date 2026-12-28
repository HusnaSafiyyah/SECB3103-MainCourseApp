
import time

import pandas as pd
import requests
import streamlit as st


# ==================================================
# FUNCTION 1: FETCH GENOME FROM NCBI
# ==================================================

def fetch_genome(accession):
    """
    Retrieve a genome sequence from NCBI using its accession.
    Returns the genome description and DNA sequence.
    """

    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

    parameters = {
        "db": "nuccore",
        "id": accession,
        "rettype": "fasta",
        "retmode": "text"
    }

    response = requests.get(url, params=parameters, timeout=30)
    response.raise_for_status()

    fasta_text = response.text.strip()

    if not fasta_text or not fasta_text.startswith(">"):
        raise ValueError("No valid FASTA sequence was returned.")

    lines = fasta_text.splitlines()

    description = lines[0][1:].strip()
    sequence = "".join(lines[1:]).upper()

    if not sequence:
        raise ValueError("The genome sequence is empty.")

    return description, sequence


# ==================================================
# FUNCTION 2: CALCULATE GC CONTENT
# ==================================================

def calculate_gc(sequence):
    """
    Calculate the percentage of G and C bases.
    """

    if not sequence:
        return 0.0

    gc_count = sequence.count("G") + sequence.count("C")

    return (gc_count / len(sequence)) * 100


# ==================================================
# FUNCTION 3: REVERSE COMPLEMENT
# ==================================================

def revcomp(seq):
    """
    Return the reverse complement of a DNA sequence.
    """

    complement = str.maketrans("ATCG", "TAGC")

    return seq.upper().translate(complement)[::-1]


# ==================================================
# FUNCTION 4: NAIVE STRING MATCHING
# ==================================================

def naive(p, t):
    """
    Find all occurrences of pattern p in text t.
    Return a list of starting offsets.
    """

    offsets = []

    pattern_length = len(p)
    text_length = len(t)

    if pattern_length == 0 or pattern_length > text_length:
        return offsets

    for i in range(text_length - pattern_length + 1):

        if t[i:i + pattern_length] == p:
            offsets.append(i)

    return offsets


# ==================================================
# FUNCTION 5: BOYER-MOORE MATCHING
# BAD CHARACTER RULE
# ==================================================

def boyer_moore(p, t):
    """
    Find all occurrences using the Boyer-Moore
    bad-character rule.
    """

    offsets = []

    pattern_length = len(p)
    text_length = len(t)

    if pattern_length == 0 or pattern_length > text_length:
        return offsets

    # Build the last occurrence table.
    last = {}

    for i, base in enumerate(p):
        last[base] = i

    shift = 0

    while shift <= text_length - pattern_length:

        j = pattern_length - 1

        # Compare from right to left.
        while j >= 0 and p[j] == t[shift + j]:
            j -= 1

        if j < 0:

            offsets.append(shift)

            # Move one position to allow overlapping matches.
            shift += 1

        else:

            bad_character = t[shift + j]
            last_position = last.get(bad_character, -1)

            shift += max(1, j - last_position)

    return offsets


# ==================================================
# FUNCTION 6: READ FASTQ FILE
# ==================================================

def read_fastq(uploaded_file):
    """
    Read a FASTQ file containing four lines per read.
    Return a list of dictionaries containing read names
    and DNA sequences.
    """

    content = uploaded_file.getvalue().decode("utf-8")
    lines = content.strip().splitlines()

    if len(lines) % 4 != 0:
        raise ValueError(
            "Invalid FASTQ file: each read must contain four lines."
        )

    reads = []

    for i in range(0, len(lines), 4):

        name = lines[i].strip()
        sequence = lines[i + 1].strip().upper()
        separator = lines[i + 2].strip()
        quality = lines[i + 3].strip()

        if not name.startswith("@"):
            raise ValueError(
                f"Invalid read name at line {i + 1}."
            )

        if not separator.startswith("+"):
            raise ValueError(
                f"Invalid FASTQ separator at line {i + 3}."
            )

        if len(sequence) != len(quality):
            raise ValueError(
                f"Sequence and quality lengths differ for {name}."
            )

        if not sequence or any(base not in "ATCGN" for base in sequence):
            raise ValueError(
                f"Invalid DNA sequence for {name}."
            )

        reads.append({
            "name": name[1:],
            "sequence": sequence
        })

    return reads


# ==================================================
# FUNCTION 7: MATCH READS
# ==================================================

def match_reads(reads, genome, algorithm):
    """
    Match each read against the genome on both strands.
    Return the matching results and execution time.
    """

    matching_function = {
        "Naive": naive,
        "Boyer-Moore": boyer_moore
    }[algorithm]

    results = []

    start_time = time.perf_counter()

    for read in reads:

        sequence = read["sequence"]

        # Search the original read.
        forward_offsets = matching_function(sequence, genome)

        # Search the reverse complement.
        reverse_sequence = revcomp(sequence)

        reverse_offsets = matching_function(
            reverse_sequence,
            genome
        )

        if forward_offsets and reverse_offsets:
            strand = "Forward and reverse"

        elif forward_offsets:
            strand = "Forward"

        elif reverse_offsets:
            strand = "Reverse"

        else:
            strand = "Unmatched"

        results.append({
            "name": read["name"],
            "sequence": sequence,
            "strand": strand,
            "forward_offsets": forward_offsets,
            "reverse_offsets": reverse_offsets,
            "forward_count": len(forward_offsets),
            "reverse_count": len(reverse_offsets),
            "matched": bool(forward_offsets or reverse_offsets)
        })

    execution_time = time.perf_counter() - start_time

    return results, execution_time


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Sequence Matching",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 Sequence Matching")

st.write(
    "Retrieve a genome from NCBI, match sequencing reads "
    "against the genome, and summarise the results."
)


# ==================================================
# THREE REQUIRED TABS
# ==================================================

tab1, tab2, tab3 = st.tabs([
    "1. Genome",
    "2. Matching",
    "3. Report"
])


# ==================================================
# TAB 1: GENOME
# ==================================================

with tab1:

    st.header("Genome Retrieval")

    sample_genomes = {
        "Escherichia phage lambda (NC_001416.1)": "NC_001416.1",
        "Escherichia phage phiX174 (NC_001422.1)": "NC_001422.1"
    }

    selected_genome = st.selectbox(
        "Choose a sample genome:",
        list(sample_genomes.keys()) + ["Enter another accession"]
    )

    if selected_genome == "Enter another accession":

        accession = st.text_input(
            "Enter NCBI accession:"
        ).strip()

    else:

        accession = sample_genomes[selected_genome]

    if st.button("Retrieve Genome"):

        if not accession:

            st.warning("Please enter an NCBI accession.")

        else:

            try:

                with st.spinner("Downloading genome from NCBI..."):

                    description, sequence = fetch_genome(accession)

                # Store genome for use in other tabs.
                st.session_state["genome"] = sequence
                st.session_state["genome_description"] = description
                st.session_state["genome_accession"] = accession

                # Clear previous matching results.
                st.session_state.pop("matching_results", None)

                st.success("Genome retrieved successfully!")

            except requests.RequestException as error:

                st.error(f"Unable to retrieve genome: {error}")

            except ValueError as error:

                st.error(f"Invalid genome response: {error}")

            except Exception as error:

                st.error(f"An unexpected error occurred: {error}")

    # Display retrieved genome information.
    if "genome" in st.session_state:

        genome = st.session_state["genome"]

        st.subheader("Genome Information")

        st.write(
            f"**Description:** {st.session_state['genome_description']}"
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Genome Length",
            f"{len(genome):,} bases"
        )

        col2.metric(
            "GC Content",
            f"{calculate_gc(genome):.2f}%"
        )

        st.write(
            f"**Accession:** {st.session_state['genome_accession']}"
        )

        with st.expander("Preview Genome Sequence"):

            st.code(genome[:500])


# ==================================================
# TAB 2: MATCHING
# ==================================================

with tab2:

    st.header("Sequence Matching")

    if "genome" not in st.session_state:

        st.warning(
            "Please retrieve a genome in Tab 1 before matching reads."
        )

    else:

        genome = st.session_state["genome"]

        st.write(
            f"**Selected genome:** "
            f"{st.session_state['genome_accession']}"
        )

        st.write(f"**Genome length:** {len(genome):,} bases")

        # Upload FASTQ file.
        uploaded_file = st.file_uploader(
            "Upload lambda_sim_reads.fastq",
            type=["fastq", "fq"]
        )

        if uploaded_file is not None:

            try:

                reads = read_fastq(uploaded_file)

            except (ValueError, UnicodeDecodeError) as error:

                st.error(f"Unable to read FASTQ file: {error}")

            except Exception as error:

                st.error(f"An unexpected error occurred: {error}")

            else:

                st.success(
                    f"Successfully loaded {len(reads):,} reads."
                )

                if not reads:

                    st.warning("The uploaded FASTQ file contains no reads.")

                else:

                    # Select number of reads.
                    number_of_reads = st.number_input(
                        "Number of reads to match:",
                        min_value=1,
                        max_value=len(reads),
                        value=min(100, len(reads)),
                        step=1
                    )

                    # Select algorithm.
                    algorithm = st.selectbox(
                        "Choose matching algorithm:",
                        ["Naive", "Boyer-Moore", "Both"]
                    )

                    if st.button("Start Matching"):

                        selected_reads = reads[:int(number_of_reads)]

                        st.session_state["selected_reads"] = selected_reads

                        with st.spinner(
                            "Matching reads against genome..."
                        ):

                            all_results = {}

                            if algorithm in ["Naive", "Both"]:

                                naive_results, naive_time = match_reads(
                                    selected_reads,
                                    genome,
                                    "Naive"
                                )

                                all_results["Naive"] = naive_results
                                st.session_state["naive_time"] = naive_time

                            if algorithm in ["Boyer-Moore", "Both"]:

                                bm_results, bm_time = match_reads(
                                    selected_reads,
                                    genome,
                                    "Boyer-Moore"
                                )

                                all_results["Boyer-Moore"] = bm_results
                                st.session_state["bm_time"] = bm_time

                        # Save results for Tab 3.
                        st.session_state["matching_results"] = all_results
                        st.session_state["matching_algorithm"] = algorithm
                        st.session_state["number_of_reads"] = int(
                            number_of_reads
                        )

                        st.success("Sequence matching completed!")

        # Display matching results.
        if "matching_results" in st.session_state:

            all_results = st.session_state["matching_results"]

            for algorithm_name, results in all_results.items():

                st.subheader(f"{algorithm_name} Results")

                matched_count = sum(
                    result["matched"] for result in results
                )

                st.metric(
                    "Matched Reads",
                    f"{matched_count} / {len(results)}"
                )

                result_table = pd.DataFrame([
                    {
                        "Read Name": result["name"],
                        "Strand": result["strand"],
                        "Forward Matches": result["forward_count"],
                        "Reverse Matches": result["reverse_count"],
                        "Forward Offsets": result["forward_offsets"],
                        "Reverse Offsets": result["reverse_offsets"],
                        "Matched": result["matched"]
                    }
                    for result in results
                ])

                st.dataframe(
                    result_table,
                    use_container_width=True,
                    hide_index=True
                )

            # Display execution times.
            st.subheader("Execution Time")

            time_columns = st.columns(len(all_results))

            for column, algorithm_name in zip(
                time_columns,
                all_results.keys()
            ):

                if algorithm_name == "Naive":
                    elapsed = st.session_state["naive_time"]

                else:
                    elapsed = st.session_state["bm_time"]

                column.metric(
                    f"{algorithm_name} (seconds)",
                    f"{elapsed:.6f}"
                )

            # Visualise one selected read.
            st.markdown("---")
            st.subheader("Read Alignment Visualisation")

            results_for_visualisation = next(
                iter(all_results.values())
            )

            selected_read_name = st.selectbox(
                "Select a read to visualise:",
                [result["name"] for result in results_for_visualisation]
            )

            selected_result = next(
                result for result in results_for_visualisation
                if result["name"] == selected_read_name
            )

            if selected_result["matched"]:

                st.write(f"**Read:** {selected_result['name']}")
                st.write(f"**Strand:** {selected_result['strand']}")

                offsets = (
                    selected_result["forward_offsets"]
                    + selected_result["reverse_offsets"]
                )

                selected_offset = st.selectbox(
                    "Select a matching offset:",
                    sorted(set(offsets))
                )

                read_length = len(selected_result["sequence"])

                start = max(0, selected_offset - 20)
                end = min(
                    len(genome),
                    selected_offset + read_length + 20
                )

                genome_region = genome[start:end]

                matched_sequence = genome[
                    selected_offset:selected_offset + read_length
                ]

                st.write("**Genome region:**")
                st.code(genome_region)

                st.write("**Matched sequence in the genome:**")
                st.code(matched_sequence)

                st.write(f"**Offset:** {selected_offset}")

                st.caption(
                    "Offsets start from zero."
                )

            else:

                st.warning(
                    "This read does not match the selected genome."
                )



# ==================================================
# TAB 3: REPORT
# ==================================================

with tab3:

    st.header("Matching Report")

    if "matching_results" not in st.session_state:

        st.warning(
            "Please complete sequence matching in Tab 2 before viewing the report."
        )

    else:

        all_results = st.session_state["matching_results"]

        number_of_reads = st.session_state["number_of_reads"]
        algorithm = st.session_state["matching_algorithm"]

        genome_accession = st.session_state["genome_accession"]
        genome_description = st.session_state["genome_description"]

        st.subheader("Analysis Information")

        col1, col2 = st.columns(2)

        with col1:
            st.write(f"**Genome:** {genome_description}")
            st.write(f"**Accession:** {genome_accession}")

        with col2:
            st.write(f"**Number of reads:** {number_of_reads:,}")
            st.write(f"**Algorithm:** {algorithm}")

        st.markdown("---")

        # Use the first algorithm's results for summary statistics.
        results = next(iter(all_results.values()))

        total_reads = len(results)

        matched_count = sum(
            result["matched"] for result in results
        )

        unmatched_count = total_reads - matched_count

        # Count reads with forward-strand matches.
        forward_count = sum(
            bool(result["forward_offsets"])
            for result in results
        )

        # Count reads matching only through reverse complement.
        reverse_only_count = sum(
            bool(result["reverse_offsets"])
            and not bool(result["forward_offsets"])
            for result in results
        )

        def calculate_percentage(count, total):
            if total == 0:
                return 0.0
            return (count / total) * 100

        st.subheader("Matching Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Reads",
            f"{total_reads:,}"
        )

        col2.metric(
            "Matched Reads",
            f"{matched_count:,}",
            f"{calculate_percentage(matched_count, total_reads):.2f}%"
        )

        col3.metric(
            "Unmatched Reads",
            f"{unmatched_count:,}",
            f"{calculate_percentage(unmatched_count, total_reads):.2f}%"
        )

        st.subheader("Strand Matching Results")

        col1, col2 = st.columns(2)

        col1.metric(
            "Forward Strand Matches",
            f"{forward_count:,}",
            f"{calculate_percentage(forward_count, total_reads):.2f}%"
        )

        col2.metric(
            "Reverse-Complement-Only Matches",
            f"{reverse_only_count:,}",
            f"{calculate_percentage(reverse_only_count, total_reads):.2f}%"
        )

        st.caption(
            "A read matching both strands is counted in the forward category "
            "and is not counted as reverse-complement-only."
        )

        st.markdown("---")

        # Display execution times.
        st.subheader("Algorithm Execution Time")

        time_columns = st.columns(len(all_results))

        for column, algorithm_name in zip(
            time_columns,
            all_results.keys()
        ):

            if algorithm_name == "Naive":
                elapsed = st.session_state["naive_time"]

            else:
                elapsed = st.session_state["bm_time"]

            column.metric(
                f"{algorithm_name} (seconds)",
                f"{elapsed:.6f}"
            )

        st.markdown("---")

        # Create a detailed report table.
        st.subheader("Detailed Read Matching Results")

        report_rows = []

        for algorithm_name, algorithm_results in all_results.items():

            for result in algorithm_results:

                report_rows.append({
                    "Algorithm": algorithm_name,
                    "Read Name": result["name"],
                    "Sequence": result["sequence"],
                    "Strand": result["strand"],
                    "Forward Matches": result["forward_count"],
                    "Reverse Matches": result["reverse_count"],
                    "Forward Offsets": ", ".join(
                        map(str, result["forward_offsets"])
                    ),
                    "Reverse Offsets": ", ".join(
                        map(str, result["reverse_offsets"])
                    ),
                    "Matched": result["matched"]
                })

        report_table = pd.DataFrame(report_rows)

        st.dataframe(
            report_table,
            use_container_width=True,
            hide_index=True
        )

        # Download report as CSV.
        csv_data = report_table.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Matching Report (CSV)",
            data=csv_data,
            file_name="sequence_matching_report.csv",
            mime="text/csv"
        )

        st.success("Matching report generated successfully!")

