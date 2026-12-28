import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import networkx as nx
from scipy.stats import spearmanr

from src import data_retrieval
from src.network_analysis import generate_network, get_centralities

from src.sequence_alignment import (
    center_star_msa,
    sp_score
)

from src.conservation import (
    column_entropy,
    column_conservation_scores,
    conservation_score
)


st.set_page_config(
    page_title="Protein Conservation Analysis",
    page_icon="🧬",
    layout="wide"
)

SEED_PROTEIN = "MAPK1"
DATA_FOLDER = Path("data/raw")
DATA_FOLDER.mkdir(parents=True, exist_ok=True)


def select_eligible_partners(ppi_dataframe):

    eligible_proteins = []

    if ppi_dataframe.empty:
        return eligible_proteins

    dataframe = ppi_dataframe.sort_values(
        by="score",
        ascending=False
    )

    checked_genes = set()

    progress = st.progress(0)
    status = st.empty()

    for _, row in dataframe.iterrows():

        if len(eligible_proteins) >= 20:
            break

        gene_name = row.get("preferredName_B")

        if not isinstance(gene_name, str):
            continue

        if not gene_name or gene_name == SEED_PROTEIN:
            continue

        if gene_name in checked_genes:
            continue

        checked_genes.add(gene_name)

        status.write(f"Checking {gene_name}...")

        sequences = data_retrieval.retrieve_uniprot_sequences(
            gene_name
        )

        if len(sequences) < 3:
            continue

        if "human" not in sequences:
            continue

        human_length = len(
            sequences["human"]["sequence"]
        )

        if human_length > 1000:
            continue

        eligible_proteins.append({
            "gene": gene_name,
            "string_score": float(row["score"]),
            "human_length": human_length,
            "species_count": len(sequences),
            "sequences": sequences
        })

        progress.progress(
            len(eligible_proteins) / 20
        )

    progress.empty()
    status.empty()

    return eligible_proteins


def save_protein_families(seed_protein, partners):

    seed_sequences = data_retrieval.retrieve_uniprot_sequences(
        seed_protein
    )

    families = {
        seed_protein: seed_sequences
    }

    for partner in partners:
        families[partner["gene"]] = partner["sequences"]

    retrieval_date = datetime.now().strftime("%Y-%m-%d")

    output = {
        "seed_protein": seed_protein,
        "retrieval_date": retrieval_date,
        "number_of_proteins": len(families),
        "families": families
    }

    output_path = DATA_FOLDER / (
        f"protein_families_{retrieval_date}.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(output, file, indent=4)

    return output_path


def run_conservation_analysis(families):

    analysis_results = {}

    protein_names = list(families.keys())

    progress = st.progress(0)
    status = st.empty()

    for index, protein_name in enumerate(protein_names):

        status.write(
            f"Aligning protein: {protein_name}"
        )

        species_data = families[protein_name]

        sequences = {
            species: information["sequence"]
            for species, information in species_data.items()
            if information.get("sequence")
        }

        if len(sequences) < 2:
            continue

        # Multiple Sequence Alignment
        alignment = center_star_msa(sequences)

        # Sum-of-Pairs score
        alignment_score = sp_score(alignment)

        # Calculate entropy for each alignment column
        alignment_length = len(
            next(iter(alignment.values()))
        )

        entropy_values = []

        for position in range(alignment_length):

            column = "".join(
                sequence[position]
                for sequence in alignment.values()
            )

            entropy_values.append(
                column_entropy(column)
            )

        # Per-column conservation
        column_scores = column_conservation_scores(
            alignment
        )

        # Overall conservation
        overall_score = conservation_score(
            alignment
        )

        analysis_results[protein_name] = {
            "alignment": alignment,
            "sp_score": alignment_score,
            "entropy": entropy_values,
            "column_conservation": column_scores,
            "conservation_score": overall_score,
            "species_count": len(sequences)
        }

        progress.progress(
            (index + 1) / len(protein_names)
        )

    progress.empty()
    status.empty()

    return analysis_results


st.title("🧬 Protein Conservation Analysis")

st.write(
    "Are well-connected proteins well conserved?"
)

st.info(
    f"Assigned seed protein: {SEED_PROTEIN}"
)


st.header("Task 1: Protein Interaction Retrieval")

st.subheader("1.1 Retrieve STRING Interactions")

if st.button("Retrieve STRING Data"):

    try:

        with st.spinner("Retrieving STRING interactions..."):

            ppi_data = data_retrieval.retrieve_ppi_string(
                SEED_PROTEIN
            )

            st.session_state["ppi_data"] = ppi_data

            output_path = data_retrieval.save_retrieved_data(
                ppi_data,
                "MAPK1_interactions"
            )

        st.success(
            f"Retrieved {len(ppi_data)} interactions."
        )

        st.write(f"Saved to: `{output_path}`")

    except Exception as error:

        st.error(f"STRING retrieval failed: {error}")


if "ppi_data" in st.session_state:

    st.dataframe(
        st.session_state["ppi_data"],
        use_container_width=True,
        hide_index=True
    )


st.subheader("1.2 Select Eligible Protein Partners")

if st.button("Find Eligible Partners"):

    if "ppi_data" not in st.session_state:

        st.warning("Retrieve STRING data first.")

    else:

        try:

            with st.spinner(
                "Checking UniProt sequences..."
            ):

                partners = select_eligible_partners(
                    st.session_state["ppi_data"]
                )

                st.session_state["partners"] = partners

                if partners:

                    output_path = save_protein_families(
                        SEED_PROTEIN,
                        partners
                    )

                    st.success(
                        f"Found {len(partners)} eligible partners."
                    )

                    st.write(
                        f"Protein families saved to: `{output_path}`"
                    )

                else:

                    st.warning(
                        "No eligible partners were found."
                    )

        except Exception as error:

            st.error(
                f"Partner selection failed: {error}"
            )


if "partners" in st.session_state:

    partner_table = pd.DataFrame([
        {
            "Gene": partner["gene"],
            "STRING Score": partner["string_score"],
            "Human Length": partner["human_length"],
            "Species Count": partner["species_count"]
        }
        for partner in st.session_state["partners"]
    ])

    st.dataframe(
        partner_table,
        use_container_width=True,
        hide_index=True
    )

    st.metric(
        "Eligible Partners",
        len(st.session_state["partners"])
    )

    st.metric(
        "Total Proteins",
        len(st.session_state["partners"]) + 1
    )


st.subheader("1.3 Retrieve 21-Protein Network")

if "partners" in st.session_state:

    if len(st.session_state["partners"]) == 20:

        if st.button("Retrieve 21-Protein Network"):

            protein_names = [SEED_PROTEIN] + [
                partner["gene"]
                for partner in st.session_state["partners"]
            ]

            try:

                with st.spinner(
                    "Retrieving network interactions..."
                ):

                    network_data = (
                        data_retrieval.retrieve_network_string(
                            protein_names
                        )
                    )

                    st.session_state["network_data"] = network_data

                    output_path = (
                        data_retrieval.save_network_data(
                            network_data
                        )
                    )

                st.success(
                    f"Retrieved {len(network_data)} network interactions."
                )

                st.write(f"Saved to: `{output_path}`")

            except Exception as error:

                st.error(
                    f"Network retrieval failed: {error}"
                )

    else:

        st.warning(
            "Exactly 20 eligible partners are required."
        )


if "network_data" in st.session_state:

    st.dataframe(
        st.session_state["network_data"],
        use_container_width=True,
        hide_index=True
    )


st.markdown("---")

st.header(
    "Task 2: Multiple Sequence Alignment "
    "and Conservation Analysis"
)

st.write(
    "Centre-Star MSA is used to align protein sequences "
    "from different species. The aligned sequences are "
    "then evaluated using Sum-of-Pairs scoring and "
    "Shannon entropy."
)


if st.button("Run MSA and Conservation Analysis"):

    try:

        family_files = sorted(
            DATA_FOLDER.glob("protein_families_*.json"),
            reverse=True
        )

        if not family_files:

            st.error(
                "Protein family data was not found. "
                "Complete Task 1 first."
            )

        else:

            with open(
                family_files[0],
                "r",
                encoding="utf-8"
            ) as file:

                family_data = json.load(file)

            families = family_data["families"]

            with st.spinner(
                "Performing alignment and conservation analysis..."
            ):

                results = run_conservation_analysis(
                    families
                )

            st.session_state["analysis_results"] = results

            st.success(
                f"Analysis completed for {len(results)} protein families."
            )

    except Exception as error:

        st.error(
            f"Conservation analysis failed: {error}"
        )


if "analysis_results" in st.session_state:

    results = st.session_state["analysis_results"]

    if results:

        st.subheader("Overall Conservation Results")

        summary_data = []

        for protein_name, result in results.items():

            alignment_length = len(
                next(iter(result["alignment"].values()))
            )

            summary_data.append({
                "Protein": protein_name,
                "Species": result["species_count"],
                "Alignment Length": alignment_length,
                "SP Score": result["sp_score"],
                "Conservation Score": round(
                    result["conservation_score"], 4
                )
            })

        summary_df = pd.DataFrame(summary_data)

        st.dataframe(
            summary_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Conservation Results",
            summary_df.to_csv(index=False),
            file_name="protein_conservation_results.csv",
            mime="text/csv"
        )

        # Select protein
        st.markdown("---")

        st.subheader("Detailed Protein Analysis")

        selected_protein = st.selectbox(
            "Select protein:",
            list(results.keys())
        )

        selected_result = results[selected_protein]

        st.write(
            f"**Protein:** {selected_protein}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Species",
            selected_result["species_count"]
        )

        col2.metric(
            "Sum-of-Pairs",
            selected_result["sp_score"]
        )

        col3.metric(
            "Conservation Score",
            f"{selected_result['conservation_score']:.4f}"
        )

        # Display alignment
        st.subheader("Multiple Sequence Alignment")

        alignment_df = pd.DataFrame([
            {
                "Species": species,
                "Aligned Sequence": sequence
            }
            for species, sequence
            in selected_result["alignment"].items()
        ])

        st.dataframe(
            alignment_df,
            use_container_width=True,
            hide_index=True
        )

        # Display entropy and conservation
        st.subheader("Column Entropy and Conservation")

        conservation_df = pd.DataFrame({
            "Position": range(
                1,
                len(selected_result["entropy"]) + 1
            ),
            "Entropy": selected_result["entropy"],
            "Conservation": selected_result["column_conservation"]
        })

        st.dataframe(
            conservation_df,
            use_container_width=True,
            hide_index=True
        )

        # Conservation graph
        st.subheader("Conservation Across Alignment")

        plot_df = conservation_df.dropna(
            subset=["Conservation"]
        )

        if not plot_df.empty:

            st.line_chart(
                plot_df.set_index("Position")["Conservation"]
            )


st.markdown("---")
st.header("Task 3: Protein Interaction Network Analysis")

st.write(
    "The interaction network is generated from STRING data. "
    "Each node represents a protein, while each edge represents "
    "a protein interaction. The five required centrality measures "
    "are calculated using NetworkX."
)

if "network_data" not in st.session_state:
    st.warning(
        "Retrieve the 21-protein network in Task 1.3 before running "
        "the network analysis."
    )
else:
    if st.button("Run Network Analysis"):
        try:
            network_dataframe = st.session_state["network_data"].copy()

            # Create the graph using STRING interaction data.
            protein_graph = generate_network(network_dataframe)

            # Add all 21 selected proteins, including any proteins
            # that may not have an edge in the returned network.
            protein_names = [SEED_PROTEIN]

            if "partners" in st.session_state:
                protein_names.extend(
                    partner["gene"]
                    for partner in st.session_state["partners"]
                )

            protein_graph.add_nodes_from(protein_names)

            # Calculate the five centrality measures.
            centrality_dataframe = get_centralities(protein_graph)

            st.session_state["protein_graph"] = protein_graph
            st.session_state["centrality_dataframe"] = centrality_dataframe

            st.success("Network analysis completed successfully.")

        except Exception as error:
            st.error(f"Network analysis failed: {error}")

if "protein_graph" in st.session_state:
    protein_graph = st.session_state["protein_graph"]
    centrality_dataframe = st.session_state["centrality_dataframe"]

    st.subheader("Protein Interaction Network")

    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("Number of proteins (nodes)", protein_graph.number_of_nodes())
    metric_col2.metric("Number of interactions (edges)", protein_graph.number_of_edges())

    if protein_graph.number_of_nodes() > 0:
        figure, axis = plt.subplots(figsize=(12, 8))
        positions = nx.spring_layout(
            protein_graph,
            seed=42,
            weight="weight"
        )

        nx.draw_networkx(
            protein_graph,
            positions,
            ax=axis,
            with_labels=True,
            node_size=900,
            font_size=8,
            width=1.2
        )

        axis.set_title("MAPK1 Protein Interaction Network")
        axis.axis("off")
        st.pyplot(figure)
        plt.close(figure)

    st.subheader("Centrality Results")

    st.write(
        "Degree measures the proportion of possible direct connections. "
        "Betweenness measures how often a protein lies on shortest paths. "
        "Closeness measures distance to other proteins. Eigenvector and "
        "PageRank give higher importance to proteins connected to "
        "important or well-connected proteins."
    )

    st.dataframe(
        centrality_dataframe.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Centrality Results",
        centrality_dataframe.to_csv(index=False),
        file_name="protein_centrality_results.csv",
        mime="text/csv"
    )

    st.subheader("Individual Protein Centrality")

    selected_network_protein = st.selectbox(
        "Select a protein to inspect:",
        centrality_dataframe["Protein"].tolist(),
        key="selected_network_protein"
    )

    selected_centrality = centrality_dataframe.loc[
        centrality_dataframe["Protein"] == selected_network_protein
    ].iloc[0]

    centrality_columns = st.columns(5)

    centrality_names = [
        "Degree",
        "Betweenness",
        "Closeness",
        "Eigenvector",
        "PageRank"
    ]

    for column, centrality_name in zip(
        centrality_columns,
        centrality_names
    ):
        column.metric(
            centrality_name,
            f"{selected_centrality[centrality_name]:.4f}"
        )





# ==================================================
# TASK 5: CONSERVATION AND CENTRALITY CORRELATION
# ==================================================

st.markdown("---")
st.header("Task 5: Conservation and Network Centrality")

st.write(
    "This section compares each protein's overall conservation score "
    "with its five network centrality measures. Spearman's rank "
    "correlation is used to measure the strength and direction of "
    "a monotonic relationship."
)

if (
    "analysis_results" not in st.session_state
    or "centrality_dataframe" not in st.session_state
):
    st.warning(
        "Complete Task 2 (MSA and conservation analysis) and "
        "Task 3 (network centrality analysis) before running Task 5."
    )
else:
    conservation_results = st.session_state["analysis_results"]
    centrality_results = st.session_state["centrality_dataframe"].copy()

    conservation_summary = pd.DataFrame([
        {
            "Protein": protein_name,
            "Conservation Score": result["conservation_score"]
        }
        for protein_name, result in conservation_results.items()
    ])

    comparison_df = pd.merge(
        conservation_summary,
        centrality_results,
        on="Protein",
        how="inner"
    )

    centrality_names = [
        "Degree",
        "Betweenness",
        "Closeness",
        "Eigenvector",
        "PageRank"
    ]

    if comparison_df.empty:
        st.error(
            "No matching protein names were found between the "
            "conservation and centrality results."
        )
    else:
        comparison_df = comparison_df.dropna(
            subset=["Conservation Score"] + centrality_names
        )

        st.metric(
            "Proteins included in correlation analysis",
            len(comparison_df)
        )

        st.dataframe(
            comparison_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        if len(comparison_df) < 3:
            st.warning(
                "Fewer than three proteins have both conservation and "
                "centrality results. Correlations may be unreliable. "
                "Check that Task 2 produced results for the protein families."
            )
        else:
            correlation_rows = []

            for centrality_name in centrality_names:
                correlation_result = spearmanr(
                    comparison_df["Conservation Score"],
                    comparison_df[centrality_name]
                )

                rho = float(correlation_result.statistic)
                p_value = float(correlation_result.pvalue)

                correlation_rows.append({
                    "Centrality": centrality_name,
                    "Spearman rho": rho,
                    "P-value": p_value,
                    "Number of proteins": len(comparison_df)
                })

            correlation_df = pd.DataFrame(correlation_rows)
            st.session_state["correlation_dataframe"] = correlation_df

            st.subheader("Spearman Correlation Results")

            display_correlation_df = correlation_df.copy()
            display_correlation_df["Spearman rho"] = (
                display_correlation_df["Spearman rho"].round(4)
            )
            display_correlation_df["P-value"] = (
                display_correlation_df["P-value"].apply(
                    lambda value: round(value, 4)
                    if pd.notna(value) else "N/A"
                )
            )

            st.dataframe(
                display_correlation_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download Correlation Results",
                correlation_df.to_csv(index=False),
                file_name="conservation_centrality_correlations.csv",
                mime="text/csv"
            )

            st.subheader("Scatter Plots: Conservation vs Centrality")

            for start in range(0, 4, 2):
                plot_columns = st.columns(2)

                for column, centrality_name in zip(
                    plot_columns,
                    centrality_names[start:start + 2]
                ):
                    with column:
                        figure, axis = plt.subplots(figsize=(6, 4))

                        axis.scatter(
                            comparison_df[centrality_name],
                            comparison_df["Conservation Score"]
                        )

                        axis.set_xlabel(f"{centrality_name} centrality")
                        axis.set_ylabel("Conservation score")
                        axis.set_title(
                            f"Conservation vs {centrality_name}"
                        )
                        axis.grid(True, alpha=0.3)

                        rho_value = correlation_df.loc[
                            correlation_df["Centrality"] == centrality_name,
                            "Spearman rho"
                        ].iloc[0]

                        axis.text(
                            0.05,
                            0.95,
                            f"Spearman rho = {rho_value:.3f}",
                            transform=axis.transAxes,
                            verticalalignment="top"
                        )

                        st.pyplot(figure)
                        plt.close(figure)

            # The fifth plot is displayed in its own row.
            centrality_name = centrality_names[-1]
            figure, axis = plt.subplots(figsize=(6, 4))

            axis.scatter(
                comparison_df[centrality_name],
                comparison_df["Conservation Score"]
            )

            axis.set_xlabel(f"{centrality_name} centrality")
            axis.set_ylabel("Conservation score")
            axis.set_title(f"Conservation vs {centrality_name}")
            axis.grid(True, alpha=0.3)

            rho_value = correlation_df.loc[
                correlation_df["Centrality"] == centrality_name,
                "Spearman rho"
            ].iloc[0]

            axis.text(
                0.05,
                0.95,
                f"Spearman rho = {rho_value:.3f}",
                transform=axis.transAxes,
                verticalalignment="top"
            )

            st.pyplot(figure)
            plt.close(figure)


            st.subheader("Interpretation")

            # Check whether any correlation is statistically significant.
            significant_results = correlation_df[
                correlation_df["P-value"] < 0.05
            ]

            strongest_result = correlation_df.loc[
                correlation_df["Spearman rho"].abs().idxmax()
            ]

            strongest_name = strongest_result["Centrality"]
            strongest_rho = strongest_result["Spearman rho"]
            strongest_p = strongest_result["P-value"]

            # Describe the strength of the strongest correlation.
            if abs(strongest_rho) >= 0.7:
                strength = "strong"
            elif abs(strongest_rho) >= 0.4:
                strength = "moderate"
            elif abs(strongest_rho) >= 0.2:
                strength = "weak"
            else:
                strength = "very weak"

            if strongest_rho > 0:
                direction = "positive"
            elif strongest_rho < 0:
                direction = "negative"
            else:
                direction = "no"

            if significant_results.empty:
                conclusion = (
                    "None of the five centrality measures has a "
                    "statistically significant correlation with "
                    "protein conservation (p > 0.05). Therefore, "
                    "the results do not provide evidence that "
                    "well-connected proteins are more conserved."
                )
            else:
                conclusion = (
                    f"{len(significant_results)} centrality measure(s) "
                    "show a statistically significant correlation "
                    "with conservation. This suggests that the "
                    "relationship should be examined further."
                )

            interpretation = f"""
The results show a {strength} {direction} relationship between
protein conservation and the strongest centrality measure,
{strongest_name} (Spearman rho = {strongest_rho:.4f},
p-value = {strongest_p:.4f}).

{conclusion}

There are two reasons why these findings may not generalise.
First, the analysis includes only {len(comparison_df)} proteins,
which may not represent the wider human protein network.
Second, the analysis depends on available STRING interactions
and UniProt sequences across selected species. Missing or
incomplete biological data may affect the results.
"""

            st.write(interpretation)

            st.caption(
                "This interpretation is generated automatically "
                "from the correlation results."
            )


st.markdown("---")

st.header("Assignment Progress")

progress_items = {
    "STRING interaction retrieval": "ppi_data" in st.session_state,
    "Eligible protein selection": "partners" in st.session_state,
    "21-protein network retrieval": "network_data" in st.session_state,
    "MSA and conservation analysis": "analysis_results" in st.session_state,
    "Network centrality analysis": "centrality_dataframe" in st.session_state,
    "Conservation-centrality correlation analysis": "correlation_dataframe" in st.session_state
}

for task, completed in progress_items.items():

    if completed:
        st.write(f"✅ {task}")
    else:
        st.write(f"⬜ {task}")


st.markdown("---")

st.caption(
    "SECB3103 Assignment 1 | Protein Conservation Analysis"
)
