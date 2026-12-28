import networkx as nx
import pandas as pd


def generate_network(dataframe):
    """
    Generate a protein interaction network from STRING data.

    Nodes represent proteins.
    Edges represent interactions.
    Edge weights represent STRING combined scores.
    """

    graph = nx.Graph()

    if dataframe is None or dataframe.empty:
        return graph

    required_columns = [
        "preferredName_A",
        "preferredName_B",
        "score"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required STRING columns: {missing_columns}"
        )

    for _, row in dataframe.iterrows():
        protein_a = row["preferredName_A"]
        protein_b = row["preferredName_B"]

        if pd.isna(protein_a) or pd.isna(protein_b):
            continue

        protein_a = str(protein_a).strip()
        protein_b = str(protein_b).strip()

        if not protein_a or not protein_b:
            continue

        score = float(row["score"])

        if score < 0.7:
            continue

        graph.add_edge(
            protein_a,
            protein_b,
            weight=score,
            distance=1 / score
        )

    return graph


def get_centralities(network_graph):
    """
    Calculate the five required NetworkX centrality measures.
    """

    if network_graph is None:
        raise ValueError("Network graph cannot be None.")

    if network_graph.number_of_nodes() == 0:
        return pd.DataFrame(
            columns=[
                "Protein",
                "Degree",
                "Betweenness",
                "Closeness",
                "Eigenvector",
                "PageRank"
            ]
        )

    # Degree centrality
    degree = nx.degree_centrality(network_graph)

    # Betweenness centrality
    betweenness = nx.betweenness_centrality(
        network_graph,
        weight="distance"
    )

    # Closeness centrality
    closeness = nx.closeness_centrality(
        network_graph,
        distance="distance"
    )

    # Eigenvector centrality
    try:
        eigenvector = nx.eigenvector_centrality(
            network_graph,
            max_iter=1000,
            weight="weight"
        )
    except nx.PowerIterationFailedConvergence:
        # Use the largest connected component if convergence fails.
        largest_component = max(
            nx.connected_components(network_graph),
            key=len
        )

        subgraph = network_graph.subgraph(largest_component).copy()

        component_scores = nx.eigenvector_centrality(
            subgraph,
            max_iter=2000,
            weight="weight"
        )

        eigenvector = {
            node: component_scores.get(node, 0.0)
            for node in network_graph.nodes()
        }

    # PageRank
    pagerank = nx.pagerank(
        network_graph,
        weight="weight"
    )

    results = pd.DataFrame({
        "Protein": list(network_graph.nodes()),
        "Degree": [
            degree[node] for node in network_graph.nodes()
        ],
        "Betweenness": [
            betweenness[node] for node in network_graph.nodes()
        ],
        "Closeness": [
            closeness[node] for node in network_graph.nodes()
        ],
        "Eigenvector": [
            eigenvector[node] for node in network_graph.nodes()
        ],
        "PageRank": [
            pagerank[node] for node in network_graph.nodes()
        ]
    })

    return results.sort_values(
        by="Degree",
        ascending=False
    ).reset_index(drop=True)
