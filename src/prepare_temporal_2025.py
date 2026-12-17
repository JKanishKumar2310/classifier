"""Prepare 2025 SIDERITE temporal test set and 2025 full property-matched dataset."""

import os
from pathlib import Path
import random
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

RDLogger.DisableLog("rdApp.*")

SEED = 2025
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
OUT_DIR = DATA_DIR / "processed"
UNIQUE_2025_PATH = DATA_DIR / "raw" / "siderite_2025" / "SIDERITE_unique_structures_20251231.xlsx"
COCONUT_PATH = DATA_DIR / "raw" / "COCONUT_r.txt"

MATCHED_2023_PATH = OUT_DIR / "siderite_vs_coconut_matched.csv"
RANDOM_2023_PATH = OUT_DIR / "siderite_vs_coconut_random.csv"
PU_PATH = OUT_DIR / "coconut_pu_unlabeled.csv"

META_COLS = [
    "Siderophore ID",
    "Siderophore name",
    "Ligand Type",
    "Biosynthetic Type",
    "Bacteria",
    "Fungi",
    "Plant",
    "Animal",
    "Phylum",
]
PROP_COLS = ["MW", "cLogP", "TPSA", "HBD", "HBA", "RotBonds"]


def standardize_mol(smiles: str, lfc, uncharger, te):
    """Parse SMILES, strip salts/metals, normalize tautomers, recheck post-canon, return (canon, ik14, mol)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    try:
        mol = rdMolStandardize.MetalDisconnector().Disconnect(mol)
        mol = lfc.choose(mol)
        mol = uncharger.uncharge(mol)
        mol = te.Canonicalize(mol)
        canon = Chem.MolToSmiles(mol, isomericSmiles=False)
        mol_recheck = Chem.MolFromSmiles(canon)
        if mol_recheck is None:
            return None
        ik14 = Chem.MolToInchiKey(mol_recheck)[:14]
        if not ik14 or len(ik14) < 14:
            return None
        return canon, ik14, mol_recheck
    except Exception:
        return None


def compute_props(mol) -> dict:
    return {
        "MW": Descriptors.MolWt(mol),
        "cLogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Descriptors.NumHDonors(mol),
        "HBA": Descriptors.NumHAcceptors(mol),
        "RotBonds": Descriptors.NumRotatableBonds(mol),
    }


def match_negatives(pos_df: pd.DataFrame, neg_pool: pd.DataFrame) -> pd.DataFrame:
    """1:1 greedy nearest-neighbor property matching in standardized 6D space."""
    scaler = StandardScaler()
    pos_X = scaler.fit_transform(pos_df[PROP_COLS].values)
    neg_X = scaler.transform(neg_pool[PROP_COLS].values)

    nn = NearestNeighbors(n_neighbors=min(50, len(neg_pool)), metric="euclidean")
    nn.fit(neg_X)
    _, indices = nn.kneighbors(pos_X)

    used_neg = set()
    matched_idx = []
    for i, row_nn in enumerate(indices):
        chosen = None
        for idx in row_nn:
            if idx not in used_neg:
                chosen = int(idx)
                break
        if chosen is None:
            dists = np.linalg.norm(neg_X - pos_X[i], axis=1)
            for idx in np.argsort(dists):
                if idx not in used_neg:
                    chosen = int(idx)
                    break
        used_neg.add(chosen)
        matched_idx.append(chosen)

    return neg_pool.iloc[matched_idx].reset_index(drop=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)

    lfc = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(50)
    te.SetMaxTransforms(50)

    # 1. Load 2023 train/matched/random/PU InChIKey[:14]
    df_m23 = pd.read_csv(MATCHED_2023_PATH)
    df_r23 = pd.read_csv(RANDOM_2023_PATH)
    ik14_2023_all = set(df_m23["inchikey14"]).union(set(df_r23["inchikey14"]))
    if os.path.exists(PU_PATH):
        df_pu = pd.read_csv(PU_PATH)
        ik14_2023_all = ik14_2023_all.union(set(df_pu["inchikey14"]))

    # 2. Load & standardize 2025 unique structures
    u25 = pd.read_excel(UNIQUE_2025_PATH)
    seen_pos = set()
    pos_rows = []
    for _, row in u25.iterrows():
        res = standardize_mol(row["Canonical SMILES"], lfc, uncharger, te)
        if res is None:
            continue
        canon, ik14, mol = res
        if ik14 in seen_pos:
            continue
        seen_pos.add(ik14)
        props = compute_props(mol)
        meta = {c: row.get(c, None) for c in META_COLS}
        pos_rows.append(
            {
                "source_id": str(row["Siderophore ID"]),
                "smiles": canon,
                "inchikey14": ik14,
                "label": 1,
                **props,
                **meta,
            }
        )

    pos_2025_full = pd.DataFrame(pos_rows)
    pos_2025_unseen = pos_2025_full[~pos_2025_full["inchikey14"].isin(ik14_2023_all)].reset_index(drop=True)
    print(f"2025 SIDERITE: {len(u25)} raw -> {len(pos_2025_full)} standardized unique -> {len(pos_2025_unseen)} unseen vs 2023")

    # 3. Sample clean COCONUT negatives from COCONUT_r.txt (excluding all 2023 & 2025 InChIKey[:14])
    with open(COCONUT_PATH, "r") as f:
        coconut_lines = [line.strip() for line in f if line.strip()]

    exclude_all = ik14_2023_all.union(set(pos_2025_full["inchikey14"]))
    cand_idx = random.sample(range(len(coconut_lines)), 8000)
    seen_neg = set(exclude_all)
    neg_rows = []
    for idx in cand_idx:
        res = standardize_mol(coconut_lines[idx], lfc, uncharger, te)
        if res is None:
            continue
        canon, ik14, mol = res
        if ik14 in seen_neg:
            continue
        seen_neg.add(ik14)
        props = compute_props(mol)
        neg_rows.append(
            {
                "source_id": f"COCONUT_2025_{idx}",
                "smiles": canon,
                "inchikey14": ik14,
                "label": 0,
                **props,
            }
        )
    neg_pool = pd.DataFrame(neg_rows)
    print(f"Clean COCONUT negative pool: {len(neg_pool)} standardized unique")

    # 4. Build siderite_2025_temporal_test.csv (unseen 2025 positives + 1:1 matched unseen negatives)
    neg_temp = match_negatives(pos_2025_unseen, neg_pool)
    df_temporal = pd.concat([pos_2025_unseen, neg_temp], ignore_index=True)
    assert len(set(df_temporal["inchikey14"]).intersection(ik14_2023_all)) == 0, "Temporal test overlaps 2023!"
    temp_path = os.path.join(OUT_DIR, "siderite_2025_temporal_test.csv")
    df_temporal.to_csv(temp_path, index=False)
    print(f"Saved {temp_path}: {len(df_temporal)} rows ({len(pos_2025_unseen)} pos, {len(neg_temp)} neg)")

    # 5. Build siderite_2025_full_matched.csv (all 2025 positives + 1:1 matched negatives)
    neg_full = match_negatives(pos_2025_full, neg_pool)
    df_full = pd.concat([pos_2025_full, neg_full], ignore_index=True)
    full_path = os.path.join(OUT_DIR, "siderite_2025_full_matched.csv")
    df_full.to_csv(full_path, index=False)
    print(f"Saved {full_path}: {len(df_full)} rows ({len(pos_2025_full)} pos, {len(neg_full)} neg)")


if __name__ == "__main__":
    main()
