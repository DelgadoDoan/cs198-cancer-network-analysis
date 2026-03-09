# analysis_cp.py
# Core–Periphery Analysis for Cancer PPI Networks
# Undergraduate Thesis – Feb 2026
#
# NOTE:
# This implementation is intentionally conservative.
# We prioritize interpretability, robustness, and reproducibility
# over maximal mathematical sophistication.

import numpy as np
import pandas as pd
import networkx as nx
import pickle
import logging
from pathlib import Path
from typing import Dict, Tuple
from scipy.stats import mannwhitneyu

# ======================================================
# 1. CONFIGURATION
# ======================================================
class Config:
    BASE_DIR = Path("data")
    CACHE_DIR = Path("cache")
    RESULTS_DIR = Path("results_cp")

    # Inputs
    GRAPH_CACHE = CACHE_DIR / "G_full.pkl"
    CANCER_DATA_DIR = Path("processed")
    DEPMAP_FILE = BASE_DIR / "depmap/CRISPRGeneEffect.csv"
    DGIDB_FILE = BASE_DIR / "dgidb/interactions.tsv"

    # Parameters
    CORE_PERCENTILE = 80   # top 20% = core (defensible, literature-consistent)
    ESSENTIALITY_THRESHOLD = -0.5

Config.RESULTS_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ======================================================
# 2. UTILITY FUNCTIONS
# ======================================================
def load_graph() -> nx.Graph:
    with open(Config.GRAPH_CACHE, "rb") as f:
        return pickle.load(f)

def load_depmap() -> Dict[str, float]:
    """
    Loads DepMap CRISPRGeneEffect.csv (25Q3+ format).

    Format:
    - Rows: cell line models
    - Columns: 'GENE_SYMBOL (EntrezID)'
    - Values: Chronos-corrected gene effect scores

    Returns:
    dict: gene_symbol -> mean_gene_effect
    """
    df = pd.read_csv(Config.DEPMAP_FILE)

    # First column is model identifier (often 'Unnamed: 0')
    gene_cols = df.columns[1:]

    depmap = {}

    for col in gene_cols:
        # Extract gene symbol before the space or '('
        gene = col.split(" ")[0].upper().strip()

        values = pd.to_numeric(df[col], errors="coerce")
        mean_effect = values.mean()

        if pd.notna(mean_effect):
            depmap[gene] = mean_effect

    logger.info(f"Loaded DepMap essentiality for {len(depmap)} genes")
    return depmap

def load_dgidb() -> set:
    df = pd.read_csv(Config.DGIDB_FILE, sep="\t")
    return set(df["gene_name"].astype(str).str.upper())

# ======================================================
# 3. CORE–PERIPHERY ANALYSIS
# ======================================================
def extract_lcc(G: nx.Graph) -> nx.Graph:
    """
    CP methods assume connected graphs.
    This is non-negotiable and often ignored in weaker papers.
    """
    components = list(nx.connected_components(G))
    if not components:
        return nx.Graph()
    lcc_nodes = max(components, key=len)
    return G.subgraph(lcc_nodes).copy()

def spectral_core_size(G: nx.Graph) -> int:
    """
    Beltran–Valdez–inspired heuristic:
    - Compute adjacency spectrum
    - Use eigengap as proxy for core size

    IMPORTANT LIMITATION:
    This is NOT a full polynomial reconstruction.
    It is a justified approximation suitable for undergraduate work.
    """
    A = nx.to_numpy_array(G)
    eigvals = np.sort(np.linalg.eigvals(A).real)[::-1]

    # First large eigengap heuristic
    gaps = np.diff(eigvals)
    core_est = int(np.argmax(gaps[:50]) + 1)  # cap search for stability

    # Defensive programming
    return max(5, min(core_est, G.number_of_nodes() // 2))

def continuous_coreness(G: nx.Graph) -> Dict[str, float]:
    """
    Continuous coreness = k-core × log(degree)
    Chosen for:
    - interpretability
    - monotonicity
    - robustness
    """
    kcore = nx.core_number(G)
    degree = dict(G.degree())
    return {
        n: kcore[n] * np.log1p(degree[n])
        for n in G.nodes()
    }

# ======================================================
# 4. BIOLOGICAL VALIDATION
# ======================================================
def validate_essentiality(coreness, depmap):
    core_vals, peri_vals = [], []

    threshold = np.percentile(list(coreness.values()), Config.CORE_PERCENTILE)
    for g, c in coreness.items():
        if g not in depmap:
            continue
        if c >= threshold:
            core_vals.append(depmap[g])
        else:
            peri_vals.append(depmap[g])

    if len(core_vals) < 10 or len(peri_vals) < 10:
        return np.nan

    _, p = mannwhitneyu(core_vals, peri_vals, alternative="less")
    return p

def druggability_fold(coreness, drugged):
    threshold = np.percentile(list(coreness.values()), Config.CORE_PERCENTILE)
    core = [g for g, c in coreness.items() if c >= threshold]
    peri = [g for g, c in coreness.items() if c < threshold]

    core_frac = sum(g in drugged for g in core) / max(len(core), 1)
    peri_frac = sum(g in drugged for g in peri) / max(len(peri), 1)

    if peri_frac == 0:
        return np.nan
    return core_frac / peri_frac

# ======================================================
# 5. NOVEL TARGET IDENTIFICATION
# ======================================================
def identify_novel_targets(coreness, depmap, drugged, top_n=10):
    candidates = []
    for g, c in coreness.items():
        if g not in depmap:
            continue
        if depmap[g] < Config.ESSENTIALITY_THRESHOLD and g not in drugged:
            score = c * abs(depmap[g])
            candidates.append((g, score))

    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[:top_n]

# ======================================================
# 6. MAIN PIPELINE
# ======================================================
def main():
    logger.info("=== Core–Periphery Analysis ===")

    G_full = load_graph()
    depmap = load_depmap()
    drugged = load_dgidb()

    results = []

    for csv in sorted(Config.CANCER_DATA_DIR.glob("*_clean.csv")):
        cancer = csv.stem.replace("_clean", "")
        genes = set(pd.read_csv(csv)["gene"].str.upper())
        G_sub = extract_lcc(G_full.subgraph(genes))

        if G_sub.number_of_nodes() < 50:
            logger.warning(f"{cancer}: Graph too small for CP analysis")
            continue

        logger.info(f"Analyzing {cancer} ({G_sub.number_of_nodes()} nodes)")

        core_size = spectral_core_size(G_sub)
        coreness = continuous_coreness(G_sub)

        ess_p = validate_essentiality(coreness, depmap)
        drug_fold = druggability_fold(coreness, drugged)
        novel = identify_novel_targets(coreness, depmap, drugged)

        results.append({
            "cancer": cancer,
            "nodes": G_sub.number_of_nodes(),
            "estimated_core_size": core_size,
            "essentiality_p": ess_p,
            "druggability_fold": drug_fold,
            "top_novel_targets": ", ".join(g for g, _ in novel)
        })

        # Save per-cancer targets
        pd.DataFrame(novel, columns=["gene", "priority_score"])\
          .to_csv(Config.RESULTS_DIR / f"{cancer}_novel_targets.csv", index=False)

    df = pd.DataFrame(results)
    df.to_csv(Config.RESULTS_DIR / "cp_summary.csv", index=False)
    print(df)

if __name__ == "__main__":
    main()