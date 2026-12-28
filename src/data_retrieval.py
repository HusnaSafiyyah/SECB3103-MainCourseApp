
import json
from datetime import datetime
from io import StringIO
from pathlib import Path

import pandas as pd
import requests


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

STRING_API = "https://string-db.org/api"
UNIPROT_API = "https://rest.uniprot.org/uniprotkb/search"

SPECIES_ID = 9606

SPECIES = {
    "human": 9606,
    "mouse": 10090,
    "rat": 10116,
    "bovine": 9913,
    "chicken": 9031,
    "african_clawed_frog": 8355,
    "zebrafish": 7955,
    "fruit_fly": 7227
}

DATA_FOLDER = Path("data/raw")
DATA_FOLDER.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# RETRIEVE STRING INTERACTIONS
# --------------------------------------------------

def retrieve_ppi_string(target_protein):

    url = f"{STRING_API}/tsv/interaction_partners"

    params = {
        "identifiers": target_protein,
        "species": SPECIES_ID,
        "required_score": 700,
        "limit": 1000
    }

    response = requests.get(
        url,
        params=params,
        timeout=60
    )

    response.raise_for_status()

    dataframe = pd.read_csv(
        StringIO(response.text),
        sep="\t"
    )

    if dataframe.empty:
        return dataframe

    dataframe["score"] = pd.to_numeric(
        dataframe["score"],
        errors="coerce"
    )

    dataframe = dataframe.dropna(subset=["score"])

    dataframe = dataframe[
        dataframe["score"] >= 0.7
    ]

    dataframe = dataframe.sort_values(
        by="score",
        ascending=False
    ).reset_index(drop=True)

    return dataframe


# --------------------------------------------------
# SAVE STRING DATA
# --------------------------------------------------

def save_retrieved_data(dataframe, filename):

    DATA_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    retrieval_date = datetime.now().strftime("%Y-%m-%d")

    output_path = DATA_FOLDER / (
        f"{filename}_{retrieval_date}.csv"
    )

    dataframe.to_csv(
        output_path,
        index=False
    )

    return output_path


# --------------------------------------------------
# RETRIEVE UNIPROT SEQUENCES
# --------------------------------------------------

def retrieve_uniprot_sequences(gene_name):

    cache_file = DATA_FOLDER / (
        f"uniprot_{gene_name}.json"
    )

    # Use previously retrieved data if available
    if cache_file.exists():

        with open(
            cache_file,
            "r",
            encoding="utf-8"
        ) as file:

            cached_data = json.load(file)

        return cached_data["sequences"]

    sequences = {}

    for species_name, taxonomy_id in SPECIES.items():

        params = {
            "query": (
                f"(gene_exact:{gene_name}) "
                f"AND (organism_id:{taxonomy_id}) "
                f"AND (reviewed:true)"
            ),
            "format": "json",
            "size": 100
        }

        response = requests.get(
            UNIPROT_API,
            params=params,
            timeout=60
        )

        response.raise_for_status()

        results = response.json().get(
            "results", []
        )

        # Find an entry with an exact gene name
        for result in results:

            genes = result.get("genes", [])

            gene_names = [
                gene.get("geneName", {}).get("value")
                for gene in genes
            ]

            if gene_name not in gene_names:
                continue

            sequence = result.get(
                "sequence", {}
            ).get("value", "")

            if not sequence:
                continue

            sequences[species_name] = {
                "accession": result.get(
                    "primaryAccession", ""
                ),
                "sequence": sequence,
                "length": len(sequence)
            }

            # Use the first exact reviewed match
            break

    # Save retrieved sequences for offline use
    cache_data = {
        "gene": gene_name,
        "retrieval_date": datetime.now().strftime(
            "%Y-%m-%d"
        ),
        "sequences": sequences
    }

    with open(
        cache_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            cache_data,
            file,
            indent=4
        )

    return sequences

# --------------------------------------------------
# RETRIEVE INTERACTIONS AMONG SELECTED PROTEINS
# --------------------------------------------------

def retrieve_network_string(protein_names):

    url = f"{STRING_API}/tsv/network"

    # Remove duplicate names and empty values
    protein_names = list(dict.fromkeys(
        name for name in protein_names
        if isinstance(name, str) and name.strip()
    ))

    if len(protein_names) < 2:
        raise ValueError(
            "At least two protein names are required."
        )

    params = {
        "identifiers": "\r".join(protein_names),
        "species": SPECIES_ID,
        "required_score": 700,
        "network_type": "functional",
        "show_query_node_labels": 1
    }

    response = requests.post(
        url,
        data=params,
        timeout=60
    )

    response.raise_for_status()

    dataframe = pd.read_csv(
        StringIO(response.text),
        sep="\t"
    )

    if dataframe.empty:
        return dataframe

    dataframe["score"] = pd.to_numeric(
        dataframe["score"],
        errors="coerce"
    )

    # Keep only interactions above the required threshold
    dataframe = dataframe.dropna(subset=["score"])
    dataframe = dataframe[dataframe["score"] >= 0.7]

    # Keep only interactions between the selected proteins
    selected = set(protein_names)

    dataframe = dataframe[
        dataframe["preferredName_A"].isin(selected)
        & dataframe["preferredName_B"].isin(selected)
    ]

    # Remove duplicate undirected edges
    dataframe["_edge_key"] = dataframe.apply(
        lambda row: tuple(sorted([
            row["preferredName_A"],
            row["preferredName_B"]
        ])),
        axis=1
    )

    dataframe = dataframe.drop_duplicates(
        subset="_edge_key"
    ).drop(columns="_edge_key")

    return dataframe.reset_index(drop=True)


# --------------------------------------------------
# SAVE SELECTED PROTEIN NETWORK
# --------------------------------------------------

def save_network_data(dataframe):

    DATA_FOLDER.mkdir(
        parents=True,
        exist_ok=True
    )

    retrieval_date = datetime.now().strftime("%Y-%m-%d")

    output_path = DATA_FOLDER / (
        f"MAPK1_21_protein_network_{retrieval_date}.csv"
    )

    dataframe.to_csv(
        output_path,
        index=False
    )

    return output_path
