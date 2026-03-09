"""
Methodology:
1. Construct Cancer-Specific PPI Networks (STRING v12).
2. Compute Topological 'Coreness' (Weighted K-Core Decomposition).
3. Validate against CRISPR Essentiality (DepMap).
4. Identify Novel (Undrugged) Core-Essential Targets.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import networkx as nx
from scipy.stats import mannwhitneyu, pearsonr
from lifelines.statistics import logrank_test

# =====================================================
# 1. CONFIGURATION & CONSTANTS
# =====================================================

# File Paths
PPI_FILE = "data/ppi/9606.protein.links.full.v12.0.txt"
ALIAS_FILE = "data/ppi/9606.protein.aliases.v12.0.txt"
DEPMAP_FILE = "data/depmap/CRISPRGeneEffect.csv"
DGIDB_FILE = "data/dgidb/interactions.tsv"
DE_GENES_DIR = "processed/"
OUTPUT_FILE = "thesis_novel_targets.csv"
XENA_DIR = "data/xena/"

# Parameters
CONFIDENCE_THRESHOLD = 700

# Limit to three cancer types (for now)
CANCERS = ["BRCA", "LUAD", "LIHC"]

# Survival Data Paths (e.g. BRCA)
SURVIVAL_FILE = "data/xena/TCGA-BRCA.survival.tsv.gz.tsv"
EXPRESSION_FILE = "data/xena/TCGA-BRCA.star_tpm.tsv.gz.tsv"

# Global Settings
np.random.seed(42)
warnings.filterwarnings("ignore")

# =====================================================
# UTILS
# =====================================================
def log_step(step, message):
    print(f"[{step}] {message}")

def extract_ensp(series):
    return series.astype(str).str.extract(r'(ENSP\d+)', expand=False)

def normalize_series(series):
    return (series - series.min()) / (series.max() - series.min())

# =====================================================
# SURVIVAL ANALYSIS MODULE
# =====================================================
def load_ensg_to_symbol_map(whitelist):
    """
    Builds an ENSG (Ensembl Gene) -> Symbol map using the STRING alias file.
    Needed because Xena uses ENSG IDs, but our pipeline uses Symbols.
    """
    log_step("Map", "Building ENSG -> Symbol mapping for Survival Analysis...")
    ensp_to_ensg = {}
    ensp_to_symbol = {}
    
    try:
        # We scan the alias file for two types of lines:
        # 1. ENSP -> Symbol (BLAST_UniProt_GN or similar)
        # 2. ENSP -> ENSG (Ensembl_gene)
        for chunk in pd.read_csv(ALIAS_FILE, sep="\t", header=None, 
                               names=["ensp", "alias", "source"], chunksize=500_000):
            
            # Filter 1: Symbols
            chunk['alias_clean'] = chunk['alias'].astype(str).str.upper().str.strip()
            
            # Grab Symbols
            syms = chunk[chunk['alias_clean'].isin(whitelist)]
            if not syms.empty:
                ensp_to_symbol.update(dict(zip(syms['ensp'], syms['alias_clean'])))
            
            # Grab Ensembl Gene IDs ("Ensembl_gene")
            # ENSG IDs start with "ENSG"
            ensgs = chunk[chunk['alias_clean'].str.startswith('ENSG')]
            if not ensgs.empty:
                ensp_to_ensg.update(dict(zip(ensgs['ensp'], ensgs['alias_clean'])))
                
        # Transitive Map: ENSG -> ENSP -> Symbol
        ensg_to_symbol = {}
        for ensp, ensg in ensp_to_ensg.items():
            if ensp in ensp_to_symbol:
                # Strip version number from ENSG (ENSG000001.5 -> ENSG000001)
                clean_ensg = ensg.split('.')[0] 
                ensg_to_symbol[clean_ensg] = ensp_to_symbol[ensp]
                
        log_success(f"Created ID Map: {len(ensg_to_symbol):,} Ensembl genes linked to Symbols.")
        return ensg_to_symbol
        
    except Exception as e:
        log_warn(f"Could not build ENSG map: {e}")
        return {}

def analyze_survival(candidates_df, expr_file, surv_file, id_map):
    """
    Performs survival analysis matching TCGA Sample IDs (Expression) 
    to TCGA Patient IDs (Survival).
    """
    if candidates_df.empty: return candidates_df

    try:
        # 1. Load Survival Data
        # Force index to be the standard 12-char Patient ID (TCGA-XX-XXXX)
        surv = pd.read_csv(surv_file, sep="\t", compression='gzip', index_col=0)
        surv.index = surv.index.astype(str).str.slice(0, 12)
        
        # Remove duplicates
        surv = surv[~surv.index.duplicated(keep='first')]
        surv = surv.dropna(subset=['OS', 'OS.time'])

        # 2. Load Expression Header to Map Samples -> Patients
        header_df = pd.read_csv(expr_file, sep="\t", compression='gzip', nrows=1)
        expr_cols = header_df.columns.tolist()

        # 3. Build Mapping Dictionary: {Sample_ID (long) -> Patient_ID (short)}
        # TCGA Barcode structure: TCGA-XX-XXXX-01...
        sample_map = {}
        for col in expr_cols:
            if col.startswith("TCGA") and len(col) >= 15:
                parts = col.split('-')
                if len(parts) >= 4:
                    sample_type = parts[3][:2] # Extract '01', '11', etc.
                    # CRITICAL: Filter for '01' (Primary Solid Tumor) only.
                    if sample_type == '01': 
                        patient_id = col[:12] # TCGA-XX-XXXX
                        # Only map if this patient actually exists in survival data
                        if patient_id in surv.index:
                            sample_map[col] = patient_id

        # Valid tumor samples are those with sample type '01' and present in survival data
        valid_tumor_samples = list(sample_map.keys())

        if len(valid_tumor_samples) < 10:
            log_warn(f"Insufficient overlap: Found {len(valid_tumor_samples)} matched tumor samples.")
            candidates_df['survival_pval'] = np.nan
            return candidates_df

        # 4. Stream & Process Genes
        target_genes = set(candidates_df['gene'].unique())
        p_values = {}
        processed_count = 0
        
        # Read expression file in chunks
        for chunk in pd.read_csv(expr_file, sep="\t", compression='gzip', index_col=0, chunksize=2000):
            # Map Index: ENSG.v -> Symbol
            chunk.index = chunk.index.map(lambda x: str(x).split('.')[0]) # Remove version
            chunk = chunk.rename(index=id_map) # Apply Whitelist Map
            
            # Find intersection with our candidates
            found_genes = chunk.index.intersection(target_genes)
            
            for gene in found_genes:
                try:
                    # 1. Get expression for VALID TUMOR SAMPLES only
                    # series index = Sample_IDs (Long)
                    expr_series = chunk.loc[gene, valid_tumor_samples]
                    
                    # 2. Split High/Low by Median
                    # Median split to define high and low expression groups
                    median_val = expr_series.median()
                    high_samples = expr_series[expr_series > median_val].index
                    low_samples = expr_series[expr_series <= median_val].index

                    # 3. Convert Sample_IDs -> Patient_IDs for Survival Lookup
                    high_patients = [sample_map[s] for s in high_samples]
                    low_patients = [sample_map[s] for s in low_samples]

                    # 4. Perform Log-Rank Test
                    # Retrieve OS and OS.time using the Patient IDs
                    T_high = surv.loc[high_patients, 'OS.time']
                    E_high = surv.loc[high_patients, 'OS']
                    
                    T_low = surv.loc[low_patients, 'OS.time']
                    E_low = surv.loc[low_patients, 'OS']

                    # Statistical constraints
                    # Need at least 5 events in each group to perform test
                    if len(T_high) < 5 or len(T_low) < 5:
                        p_values[gene] = np.nan
                    else:
                        res = logrank_test(
                            T_high, T_low, 
                            event_observed_A=E_high, event_observed_B=E_low
                        )
                        p_values[gene] = res.p_value
                        
                except Exception:
                    p_values[gene] = np.nan
                    
                processed_count += 1

            # Stop reading file if we found all genes
            if len(p_values) >= len(target_genes):
                break
        
        # 5. Map results back to dataframe
        candidates_df['survival_pval'] = candidates_df['gene'].map(p_values)

        return candidates_df

    except Exception as e:
        log_error(f"Survival analysis failed: {e}")
        candidates_df['survival_pval'] = np.nan
        return candidates_df

# =====================================================
# 2. VISUAL UTILITIES (COLORS & LOGGING)
# =====================================================

class Col:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    END = '\033[0m'

def log_header(text):
    print(f"\n{Col.BOLD}{Col.HEADER}=== {text} ==={Col.END}")

def log_step(step, text):
    print(f"{Col.BLUE}[{step}]{Col.END} {text}")

def log_success(text):
    print(f"{Col.GREEN} ✓ {text}{Col.END}")

def log_info(text):
    print(f"{Col.CYAN} ℹ {text}{Col.END}")

def log_warn(text):
    print(f"{Col.YELLOW} ⚠ {text}{Col.END}")

def log_error(text):
    print(f"{Col.RED} ✗ {text}{Col.END}")


# =====================================================
# 3. DATA LOADING & PREPROCESSING
# =====================================================

def extract_ensp(series: pd.Series) -> pd.Series:
    """Extracts 'ENSP12345' from STRING IDs."""
    return series.astype(str).str.extract(r'(ENSP\d+)', expand=False)

def normalize_series(series: pd.Series) -> pd.Series:
    """Min-Max normalization to [0, 1] range."""
    return (series - series.min()) / (series.max() - series.min())

def load_depmap():
    """Loads CRISPR gene effect data and determines orientation"""
    log_step("Data", "Loading DepMap CRISPR screens...")
    try:
        peek = pd.read_csv(DEPMAP_FILE, index_col=0, nrows=5)
        # Check if genes are columns or index
        if peek.columns.str.contains(r" \(").any():
            df = pd.read_csv(DEPMAP_FILE, index_col=0)
            df.columns = df.columns.str.split(" ").str[0].str.upper()
            essentiality = df.mean(axis=0).to_dict()
            genes = set(df.columns)
        else:
            df = pd.read_csv(DEPMAP_FILE, index_col=0)
            df.index = df.index.str.split(" ").str[0].str.upper()
            essentiality = df.mean(axis=1).to_dict()
            genes = set(df.index)
        
        log_success(f"DepMap loaded: {len(genes):,} genes processed.")
        return essentiality, genes
    except Exception as e:
        log_error(f"DepMap failed: {e}")
        return {}, set()

def load_dgidb():
    """Loads known drug-gene interactions."""
    log_step("Data", "Loading DGIdb drug targets...")
    try:
        df = pd.read_csv(DGIDB_FILE, sep="\t")
        col = 'gene_name' if 'gene_name' in df.columns else df.columns[0]
        druggable = set(df[col].dropna().astype(str).str.upper())
        log_success(f"DGIdb loaded: {len(druggable):,} druggable genes.")
        return druggable
    except Exception as e:
        log_error(f"DGIdb failed: {e}")
        return set()

def load_cancer_genes():
    """Loads cancer-specific DE gene lists from processed files."""
    log_step("Data", f"Loading cancer-specific DE genes from {DE_GENES_DIR}...")
    cancer_genes = {}
    total = 0
    for cancer in CANCERS:
        # Matches the output filename to "fix.py"
        path = os.path.join(DE_GENES_DIR, f"{cancer}_clean.csv")
        
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                genes = set(df['gene'].astype(str).str.upper().str.strip())
                cancer_genes[cancer] = genes
                total += len(genes)
            except Exception as e:
                log_warn(f"Error reading {cancer}: {e}")
                cancer_genes[cancer] = set()
        else:
            log_warn(f"File not found: {path} (Run your cleaning script first!)")
            cancer_genes[cancer] = set()
    
    log_success(f"Loaded DE lists for {len(cancer_genes)} cancers ({total} total genes).")
    return cancer_genes

# =====================================================
# 4. NETWORK CONSTRUCTION
# =====================================================

def build_string_network(whitelist: set) -> nx.Graph:
    """
    Constructs the PPI network restricted to relevant genes.
    1. Maps ENSP IDs to Gene Symbols.
    2. Filters by confidence score.
    3. Extracts largest connected component (LCC).
    """
    log_header("NETWORK CONSTRUCTION")
    
    # 1. Map ENSP -> Symbol
    log_step("Map", "Mapping ENSP IDs to Symbols...")
    ens_to_gene = {}
    try:
        for chunk in pd.read_csv(ALIAS_FILE, sep="\t", header=None, 
                               names=["ensp", "alias", "source"], chunksize=500_000):
            chunk['alias'] = chunk['alias'].astype(str).str.upper().str.strip()
            # Only keep mappings relevant to our data
            valid = chunk[chunk['alias'].isin(whitelist)]
            
            if not valid.empty:
                valid['ensp'] = extract_ensp(valid['ensp'])
                ens_to_gene.update(dict(zip(valid.ensp, valid.alias)))
    except Exception as e:
        log_error(f"Mapping failed: {e}")
        return nx.Graph()

    log_success(f"Mapped {len(ens_to_gene):,} ENSP IDs.")

    # 2. Build Graph
    log_step("Build", f"Parsing interactions (Score >= {CONFIDENCE_THRESHOLD})...")
    try:
        links = pd.read_csv(PPI_FILE, sep=" ")
        links = links[links.combined_score >= CONFIDENCE_THRESHOLD]
        
        links['g1'] = extract_ensp(links.protein1).map(ens_to_gene)
        links['g2'] = extract_ensp(links.protein2).map(ens_to_gene)
        
        # Create Graph
        G = nx.from_pandas_edgelist(links.dropna(subset=['g1', 'g2']), 'g1', 'g2')
        G.remove_edges_from(nx.selfloop_edges(G))
        
        # Keep LCC (Largest Connected Component)
        if len(G) > 0:
            LCC = max(nx.connected_components(G), key=len)
            G = G.subgraph(LCC).copy()
        
        log_success(f"Graph Built: {G.number_of_nodes():,} nodes | {G.number_of_edges():,} edges")
        return G
    except Exception as e:
        log_error(f"Graph build failed: {e}")
        return nx.Graph()

# =====================================================
# 5. CORE ANALYSIS LOGIC
# =====================================================
def analyze_cancer_topology(G: nx.Graph, cancer: str, gene_set: set, 
                           essentiality: dict, druggable: set):
    """
    Performs the coreness vs essentiality analysis for a single cancer.
    Returns: (stats_dict, candidates_df)
    """
    # 1. Induce Subgraph
    overlap = gene_set.intersection(set(G.nodes()))
    if len(overlap) < 500:
        log_warn(f"{cancer}: Insufficient overlap ({len(overlap)} genes). Skipping.")
        return None, None

    G_sub = G.subgraph(overlap)
    
    # 2. Compute Topology
    # k-core decomposition 
    core_dict = nx.core_number(G_sub)
    deg_dict = dict(G_sub.degree())

    rows = []
    for node in G_sub.nodes():
        if node in essentiality:
            # Metric: Weighted Coreness = k_core * log(degree + 1)
            rows.append({
                'cancer': cancer,
                'gene': node,
                'k_core': core_dict[node],
                'degree': deg_dict[node],
                'coreness_raw': core_dict[node] * np.log1p(deg_dict[node]),
                'essentiality': essentiality[node],
                'is_druggable': node in druggable
            })

    df = pd.DataFrame(rows)
    if df.empty: return None, None

    # 3. Normalize & Test
    df['coreness_norm'] = normalize_series(df['coreness_raw'])
    
    # Quantiles for stats
    # High = top 20%, Low = bottom 20%
    q_hi = df.coreness_norm.quantile(0.8)
    q_lo = df.coreness_norm.quantile(0.2)
    
    hi_set = df[df.coreness_norm >= q_hi]
    lo_set = df[df.coreness_norm <= q_lo]
    
    # Stats
    # Mann-Whitney: Is High Coreness associated with High Essentiality (lower score)?
    p_val = mannwhitneyu(hi_set.essentiality, lo_set.essentiality, alternative='less').pvalue
    
    # Drug Enrichment: Are core genes more likely to be druggable (fold-change)?
    drug_fold = hi_set.is_druggable.mean() / (lo_set.is_druggable.mean() + 1e-9)
    
    # Correlation
    # Pearson correlation between normalized coreness and essentiality
    # Essentiality is negative for essential genes, so we expect a negative correlation
    corr, _ = pearsonr(df.coreness_norm, df.essentiality)

    stats = {
        "n_genes": len(df),
        "p_val": p_val,
        "drug_fold": drug_fold,
        "corr": corr
    }

    # 4. Identify Novel Candidates 
    # Criteria: High Coreness AND High Essentiality (< -0.6) AND Not Druggable
    # Not Druggable means not in DGIdb known targets
    candidates = df[
        (df.coreness_norm >= q_hi) & 
        (df.essentiality < -0.6) & 
        (~df.is_druggable)
    ].copy()
    
    candidates['priority'] = candidates.coreness_norm * candidates.essentiality.abs()
    
    return stats, candidates.sort_values('priority', ascending=False)


# =====================================================
# 6. REPORTING
# =====================================================
def print_final_report(results_list, final_candidates):
    log_header("FINAL THESIS REPORT")
    
    # Table 1: Statistics
    # Shows summary stats for each cancer
    print(f"\n{Col.BOLD}1. GLOBAL TOPOLOGY STATISTICS{Col.END}")
    print(f"{'Cancer':<8} | {'N_Genes':<7} | {'P-Value':<10} | {'DrugFold':<9} | {'Corr':<6}")
    print("-" * 55)
    
    for r in results_list:
        p_str = f"{r['p_val']:.1e}" if r['p_val'] < 0.001 else f"{r['p_val']:.3f}"
        print(f"{r['cancer']:<8} | {r['n_genes']:<7} | {p_str:<10} | {r['drug_fold']:>5.2f}x   | {r['corr']:>+.3f}")

    # Table 2: Novel Targets
    # Shows top novel targets (per cancer) based on priority score 
    # Priority = coreness_norm * |essentiality|
    if final_candidates is not None and not final_candidates.empty:
        print(f"\n{Col.BOLD}2. TOP NOVEL TARGETS (Undrugged + Essential + Core){Col.END}")
        
        for cancer in final_candidates['cancer'].unique():
            print(f"\n[{cancer}]")
            # Sort by priority and take top 5
            top = final_candidates[final_candidates.cancer == cancer].sort_values('priority', ascending=False).head(20)
            
            print(f"  {'Gene':<10} {'Essentiality':<15} {'Coreness':<10} {'Priority':<10} {'Surv_P':<10}")
            print(f"  {'-'*65}")
            
            for _, row in top.iterrows():
                # Format Survival P-value safely (handle NaNs)
                if pd.isna(row.survival_pval):
                    surv_str = "N/A"
                elif row.survival_pval < 0.001:
                    surv_str = f"{row.survival_pval:.2e}"
                else:
                    surv_str = f"{row.survival_pval:.3f}"
                
                print(f"  {row.gene:<10} {row.essentiality:<15.3f} {row.coreness_norm:<10.2f} {row.priority:<10.3f} {surv_str:<10}")
    else:
        log_warn("No novel candidates found meeting strict criteria.")

# =====================================================
# 7. MAIN PIPELINE
# =====================================================
def main():
    log_header("League Of Legends Cancer Research Pipeline")
    log_info("Method: Weighted K-Core + DepMap + Survival Validation")

    # =====================================================
    # 1. DATA INGESTION
    # =====================================================
    log_header("PHASE 1: DATA INGESTION")
    
    # Load primary datasets using helper functions
    essentiality, depmap_genes = load_depmap()
    druggable = load_dgidb()
    cancer_genes = load_cancer_genes()
    
    # Create master whitelist (All relevant genes)
    # Master whitelist = DepMap genes + Druggable genes + Cancer DE genes
    whitelist = depmap_genes.union(druggable)
    for genes in cancer_genes.values():
        whitelist.update(genes)
        
    log_success(f"Whitelist created: {len(whitelist):,} unique genes.")

    # =====================================================
    # 2. NETWORK CONSTRUCTION
    # =====================================================
    log_header("PHASE 2: NETWORK CONSTRUCTION")
    
    # Build PPI Network
    # Composed only of genes in the whitelist
    G = build_string_network(whitelist)
    
    if len(G) == 0:
        log_error("Network construction failed. Exiting.")
        return

    # =====================================================
    # 3. TOPOLOGICAL ANALYSIS LOOP
    # =====================================================
    log_header("PHASE 3: TOPOLOGY ANALYSIS")
    
    results_summary = []
    all_candidates = []

    print(f"\n{'CANCER':<6} | {'NODES':<6} | {'P-VALUE':<10} | {'DRUG FOLD':<10} | {'CORR':<6}")
    print("-" * 55)

    for cancer in CANCERS:
        # Run analysis for this cancer
        # Analyze topology using coreness vs essentiality (formula: k_core * log(degree + 1))
        stats, candidates = analyze_cancer_topology(
            G, cancer, cancer_genes[cancer], essentiality, druggable
        )
        
        if stats:
            # Store summary stats for this cancer
            results_summary.append({'cancer': cancer, **stats})
            
            # Print row to terminal
            p_str = f"{stats['p_val']:.1e}" if stats['p_val'] < 0.001 else f"{stats['p_val']:.3f}"
            print(f"{cancer:<6} | {stats['n_genes']:<6} | {p_str:<10} | {stats['drug_fold']:<5.2f}x     | {stats['corr']:>+.3f}")
            
            # Store candidates if found
            if not candidates.empty:
                all_candidates.append(candidates)

    # =====================================================
    # 4. CLINICAL SURVIVAL VALIDATION 
    # =================s====================================
    log_header("PHASE 4: CLINICAL SURVIVAL VALIDATION")
    
    # Combine all candidates across cancers
    if all_candidates:
        # Build ENSG -> Symbol map for survival analysis
        ensg_map = load_ensg_to_symbol_map(whitelist)
        temp_df = pd.concat(all_candidates)
        validated_groups = []

        # Iterate through every cancer found in results
        for cancer, group in temp_df.groupby('cancer'):
            # Dynamic File Paths
            s_path = f"data/xena/TCGA-{cancer}.survival.tsv.gz.tsv"
            e_path = f"data/xena/TCGA-{cancer}.star_tpm.tsv.gz.tsv"
            
            if os.path.exists(s_path) and os.path.exists(e_path):
                log_step("Survival", f"Validating {len(group)} {cancer} candidates...")
                # Perform survival analysis
                # Survival p-values means lower p-value = stronger association with survival
                val_group = analyze_survival(group.copy(), e_path, s_path, ensg_map)
                validated_groups.append(val_group)
            else:
                log_info(f"Skipping {cancer} (Files not found in {XENA_DIR})")
                group['survival_pval'] = np.nan
                validated_groups.append(group)

        final_df = pd.concat(validated_groups)

        # =====================================================
        # 5. SAVING & REPORTING
        # =====================================================
        log_header("PHASE 5: REPORTING")

        final_df.to_csv(OUTPUT_FILE, index=False)
        log_success(f"Results saved to: {OUTPUT_FILE}")
        
        print_final_report(results_summary, final_df)
        
    else:
        log_warn("No candidates found across any cancer type.")

    log_header("PIPELINE COMPLETE")

if __name__ == "__main__":
    main()