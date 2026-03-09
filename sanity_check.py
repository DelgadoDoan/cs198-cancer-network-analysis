"""
Defensive validation script for thesis reproducibility and correctness.
"""

import pandas as pd
import numpy as np
from scipy.stats import pearsonr

INPUT_FILE = "thesis_novel_targets.csv"

def main():
    df = pd.read_csv(INPUT_FILE)

    print("\n========== SANITY CHECK REPORT ==========\n")

    # ---------------------------
    # Basic Structure
    # ---------------------------
    required_cols = {
        "cancer", "gene", "essentiality",
        "coreness_norm", "k_core", "degree", "is_druggable"
    }

    missing = required_cols - set(df.columns)
    assert not missing, f"Missing columns: {missing}"
    print("[OK] Required columns present")

    # ---------------------------
    # Naming Validity
    # ---------------------------
    bad_genes = df[~df.gene.str.match(r"^[A-Z0-9\-]+$")]
    print(f"[INFO] Invalid gene names: {len(bad_genes)}")

    # ---------------------------
    # Essentiality Distribution
    # ---------------------------
    if df.essentiality.min() > -0.5:
        print("[WARN] Essentiality values unusually high (check DepMap load)")
    else:
        print("[OK] Essentiality values in expected range")

    # ---------------------------
    # Coreness Distribution
    # ---------------------------
    for cancer in df.cancer.unique():
        sub = df[df.cancer == cancer]
        if sub.coreness_norm.std() < 0.05:
            print(f"[WARN] Low coreness variance in {cancer}")
        else:
            print(f"[OK] Coreness variance OK for {cancer}")

    # ---------------------------
    # Coreness vs Degree
    # ---------------------------
    r, _ = pearsonr(df.coreness_norm, df.degree)
    print(f"[INFO] Coreness–Degree correlation: r = {r:.3f}")

    if r > 0.9:
        print("[WARN] Coreness may be dominated by degree")
    else:
        print("[OK] Coreness not trivially equal to degree")

    # ---------------------------
    # Druggability Balance
    # ---------------------------
    drug_frac = df.is_druggable.mean()
    print(f"[INFO] Overall druggable fraction: {drug_frac:.2f}")

    if drug_frac < 0.05 or drug_frac > 0.7:
        print("[WARN] Unusual druggability fraction")

    print("\n========== SANITY CHECK COMPLETE ==========\n")

if __name__ == "__main__":
    main()
