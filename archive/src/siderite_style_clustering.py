"""Replicate SIDERITE's exact structural clustering validation (isSiderophore1 + SMILES2distance + Clustering_coconut):
1. Check SIDERITE Ligand01 / Ligand_N0 rule compliance on our 45 novel ML candidates.
2. Compute pairwise Morgan (r=2) Tanimoto matrix for SIDERITE 2025 (991) + Novel ML Candidates (45).
3. Run average-linkage hierarchical clustering with optimal leaf ordering (SciPy equivalent of MATLAB linkage + optimalleaforder).
4. Plot SIDERITE-style clustered heatmap + green/blue clade sidebar and report nearest SIDERITE co-cluster neighbors.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.cluster.hierarchy import fcluster, linkage, optimal_leaf_ordering
from scipy.spatial.distance import squareform

RDLogger.DisableLog("rdApp.*")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def load_rules():
    pos_mols, neg_mols = [], []
    with open(DATA_DIR / "Ligand01.txt") as f:
        for line in f:
            if line.strip():
                m = Chem.MolFromSmiles(line.strip())
                if m:
                    pos_mols.append(m)
    with open(DATA_DIR / "Ligand_N0.txt") as f:
        for line in f:
            if line.strip():
                m = Chem.MolFromSmiles(line.strip())
                if m:
                    neg_mols.append(m)
    return pos_mols, neg_mols


def check_siderite_rule(smi: str, pos_mols, neg_mols) -> tuple[bool, bool, bool]:
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return False, False, False
    has_pos = any(m.HasSubstructMatch(p) for p in pos_mols)
    has_neg = any(m.HasSubstructMatch(n) for n in neg_mols)
    return has_pos, has_neg, (has_pos and not has_neg)


def main() -> None:
    pos_mols, neg_mols = load_rules()

    # Load SIDERITE 2025 positives
    s25_df = pd.read_csv(DATA_DIR / "processed" / "siderite_2025_full_matched.csv")
    s25_pos = s25_df[s25_df["label"] == 1].copy().reset_index(drop=True)
    # Map Siderophore names & Ligand Type from 2025 excel
    raw25 = pd.read_excel(DATA_DIR / "siderite_2025" / "SIDERITE_unique_structures_20251231.xlsx")
    id_to_name = {str(k): v for k, v in zip(raw25["Siderophore ID"], raw25["Siderophore name"])}
    id_to_lig = {str(k): v for k, v in zip(raw25["Siderophore ID"], raw25["Ligand Type"])}

    s25_pos["group"] = "SIDERITE"
    s25_pos["display_name"] = s25_pos["source_id"].astype(str).map(id_to_name).fillna(s25_pos["source_id"].astype(str))
    s25_pos["ligand_class"] = s25_pos["source_id"].astype(str).map(id_to_lig).fillna("Unknown")

    # Load Novel ML candidates
    cand_df = pd.read_csv(RESULTS_DIR / "novel_siderophore_candidates.csv")
    cand_df["group"] = "Novel_ML"
    cand_df["display_name"] = cand_df["compound_name"].fillna(cand_df["source_id"])
    cand_df["ligand_class"] = cand_df["detected_motifs"]
    cand_df["smiles"] = cand_df["standardized_smiles"]

    # Check SIDERITE Ligand01 / Ligand_N0 rules on Novel ML candidates
    rule_res = [check_siderite_rule(s, pos_mols, neg_mols) for s in cand_df["smiles"]]
    cand_df["siderite_Ligand01_match"] = [r[0] for r in rule_res]
    cand_df["siderite_LigandN0_excluded"] = [r[1] for r in rule_res]
    cand_df["passes_siderite_rule"] = [r[2] for r in rule_res]

    combined = pd.concat(
        [
            s25_pos[["source_id", "display_name", "group", "ligand_class", "smiles"]],
            cand_df[["source_id", "display_name", "group", "ligand_class", "smiles"]],
        ],
        ignore_index=True,
    )

    fps = [MORGAN_GEN.GetFingerprint(Chem.MolFromSmiles(s)) for s in combined["smiles"]]
    n = len(fps)
    sim_mat = np.eye(n, dtype=np.float32)
    for i in range(n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        sim_mat[i, i + 1 :] = sims
        sim_mat[i + 1 :, i] = sims

    # SIDERITE Clustering_coconut.m uses average linkage + optimalleaforder on distance
    dist_mat = np.clip(1.0 - sim_mat, 0.0, 1.0)
    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method="average")
    Z_opt = optimal_leaf_ordering(Z, condensed)

    # Extract leaf order
    from scipy.cluster.hierarchy import leaves_list
    leaf_order = leaves_list(Z_opt)

    # Assign flat clusters at Tanimoto distance <= 0.65 (similarity >= 0.35) and <= 0.55 (similarity >= 0.45)
    cl_035 = fcluster(Z_opt, t=0.65, criterion="distance")
    cl_045 = fcluster(Z_opt, t=0.55, criterion="distance")
    combined["cluster_tc035"] = cl_035
    combined["cluster_tc045"] = cl_045

    # For each Novel_ML candidate, find nearest SIDERITE neighbor and co-clustering SIDERITE members
    n_sid = len(s25_pos)
    cand_rows = []
    for j in range(len(cand_df)):
        global_idx = n_sid + j
        sims_to_sid = sim_mat[global_idx, :n_sid]
        best_i = int(np.argmax(sims_to_sid))
        cid35 = cl_035[global_idx]
        co_sid_35 = combined[(combined["group"] == "SIDERITE") & (combined["cluster_tc035"] == cid35)]["display_name"].tolist()
        cid45 = cl_045[global_idx]
        co_sid_45 = combined[(combined["group"] == "SIDERITE") & (combined["cluster_tc045"] == cid45)]["display_name"].tolist()

        row = cand_df.iloc[j].to_dict()
        row["nearest_siderite_id"] = s25_pos.loc[best_i, "source_id"]
        row["nearest_siderite_name"] = s25_pos.loc[best_i, "display_name"]
        row["nearest_siderite_class"] = s25_pos.loc[best_i, "ligand_class"]
        row["nearest_siderite_tc"] = round(float(sims_to_sid[best_i]), 4)
        row["cocluster_sid_count_tc035"] = len(co_sid_35)
        row["cocluster_sid_count_tc045"] = len(co_sid_45)
        row["cocluster_examples"] = "; ".join(co_sid_35[:5])
        cand_rows.append(row)

    out_df = pd.DataFrame(cand_rows)
    out_csv = RESULTS_DIR / "novel_candidates_siderite_clustered.csv"
    out_df.to_csv(out_csv, index=False)

    # Plot SIDERITE-style clustered similarity heatmap + sidebar
    sim_sorted = sim_mat[np.ix_(leaf_order, leaf_order)]
    groups_sorted = combined["group"].iloc[leaf_order].tolist()

    fig, (ax_side, ax_hm) = plt.subplots(
        1, 2, figsize=(10, 8), gridspec_kw={"width_ratios": [0.06, 0.94]}, sharey=True
    )
    sidebar = np.array([[0 if g == "SIDERITE" else 1] for g in groups_sorted])
    from matplotlib.colors import ListedColormap
    ax_side.imshow(sidebar, aspect="auto", cmap=ListedColormap(["#2ca02c", "#1f77b4"]), interpolation="nearest")
    ax_side.set_xticks([])
    ax_side.set_yticks([])
    ax_side.set_title("Green:\nSIDERITE\nBlue:\nNovel ML", fontsize=8)

    im = ax_hm.imshow(sim_sorted, aspect="auto", cmap="jet", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax_hm.set_title("SIDERITE-Style Average-Linkage Tanimoto Clustering (991 SIDERITE + 45 Novel ML)", fontsize=11)
    ax_hm.set_xlabel("Ordered Molecules (optimal leaf ordering)")
    plt.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04, label="Morgan (r=2) Tanimoto Similarity")
    plt.tight_layout()
    out_png = RESULTS_DIR / "siderite_style_clustering.png"
    plt.savefig(out_png, dpi=150)
    plt.close()

    print(f"Saved {out_csv} and {out_png}")
    print("Passes SIDERITE Ligand01-LigandN0 rule:", int(out_df["passes_siderite_rule"].sum()), "/", len(out_df))
    print("Excluded by SIDERITE Ligand_N0 (false-negative rule trap!):", int(out_df["siderite_LigandN0_excluded"].sum()))
    print("Co-clustered with >=1 SIDERITE at Tc>=0.35:", int((out_df["cocluster_sid_count_tc035"] > 0).sum()), "/", len(out_df))
    print("Co-clustered with >=1 SIDERITE at Tc>=0.45:", int((out_df["cocluster_sid_count_tc045"] > 0).sum()), "/", len(out_df))
    cols = ["source_id", "compound_name", "passes_siderite_rule", "siderite_LigandN0_excluded", "nearest_siderite_name", "nearest_siderite_tc", "cocluster_sid_count_tc035", "cocluster_examples"]
    print(out_df[cols].head(18).to_string(index=False))


if __name__ == "__main__":
    main()
