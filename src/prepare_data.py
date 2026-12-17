"""Prepare standardized SIDERITE vs. COCONUT datasets for siderophore classification.

Includes:
- Deterministic RDKit standardization (MetalDisconnector, LargestFragmentChooser, Uncharger, TautomerEnumerator)
- Post-canonicalization RDKit re-parse validation (0 invalid SMILES)
- Deduplication by InChIKey[:14]
- Exclusion of SIDERITE rule-positive hidden chelators (Ligand01 minus Ligand_N0) from y=0 negatives
  into a separate Positive-Unlabeled (PU) candidate pool (coconut_pu_unlabeled.csv)
"""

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

SEED = 42
COCONUT_POOL_SIZE = 10000

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
OUT_DIR = DATA_DIR / "processed"
SIDERITE_PATH = DATA_DIR / "raw" / "Sid_tmap20230306.csv"
COCONUT_PATH = DATA_DIR / "raw" / "COCONUT_r.txt"
LIGAND_POS_PATH = DATA_DIR / "raw" / "Ligand01.txt"
LIGAND_NEG_PATH = DATA_DIR / "raw" / "Ligand_N0.txt"


def load_siderite_rule_mols():
    """Load SIDERITE inclusion (Ligand01) and exclusion (Ligand_N0) substructure patterns."""
    pos_mols, neg_mols = [], []
    if os.path.exists(LIGAND_POS_PATH):
        with open(LIGAND_POS_PATH) as f:
            for line in f:
                s = line.strip()
                if s:
                    m = Chem.MolFromSmiles(s)
                    if m is not None:
                        pos_mols.append(m)
    if os.path.exists(LIGAND_NEG_PATH):
        with open(LIGAND_NEG_PATH) as f:
            for line in f:
                s = line.strip()
                if s:
                    m = Chem.MolFromSmiles(s)
                    if m is not None:
                        neg_mols.append(m)
    return pos_mols, neg_mols


def matches_siderite_ligand_rule(mol, pos_mols, neg_mols) -> bool:
    """Return True if molecule matches SIDERITE's Ligand01 inclusion and not Ligand_N0 exclusion."""
    if mol is None or not pos_mols:
        return False
    has_pos = any(mol.HasSubstructMatch(p) for p in pos_mols)
    if not has_pos:
        return False
    has_neg = any(mol.HasSubstructMatch(n) for n in neg_mols)
    return not has_neg


def standardize_mol(smiles: str, lfc, uncharger, te):
    """Parse SMILES, strip salts/metals, normalize tautomers, and verify post-canon RDKit re-parse."""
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
        recheck = Chem.MolFromSmiles(canon)
        if recheck is None:
            return None
        ik14 = Chem.MolToInchiKey(recheck)[:14]
        if not ik14 or len(ik14) < 14:
            return None
        return canon, ik14, recheck
    except Exception:
        return None


def compute_props(mol) -> dict:
    """Compute the 6 physicochemical descriptors used for property matching."""
    return {
        "MW": Descriptors.MolWt(mol),
        "cLogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Descriptors.NumHDonors(mol),
        "HBA": Descriptors.NumHAcceptors(mol),
        "RotBonds": Descriptors.NumRotatableBonds(mol),
    }


def process_records(records, lfc, uncharger, te, exclude_ik14=None, pos_rule_mols=None, neg_rule_mols=None):
    """Standardize, deduplicate by InChIKey[:14], and optionally separate SIDERITE-rule hits."""
    seen = set(exclude_ik14) if exclude_ik14 else set()
    rows = []
    pu_rows = []
    for src_id, smi in records:
        res = standardize_mol(smi, lfc, uncharger, te)
        if res is None:
            continue
        canon, ik14, mol = res
        if ik14 in seen:
            continue
        seen.add(ik14)
        props = compute_props(mol)
        rec = {"source_id": src_id, "smiles": canon, "inchikey14": ik14, **props}
        if pos_rule_mols and matches_siderite_ligand_rule(mol, pos_rule_mols, neg_rule_mols):
            pu_rows.append(rec)
        else:
            rows.append(rec)
    return pd.DataFrame(rows), pd.DataFrame(pu_rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)

    lfc = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(50)
    te.SetMaxTransforms(50)

    pos_rule_mols, neg_rule_mols = load_siderite_rule_mols()
    print(f"Loaded SIDERITE rules: {len(pos_rule_mols)} inclusion, {len(neg_rule_mols)} exclusion")

    # 1. Load & standardize SIDERITE positives
    sid_df = pd.read_csv(SIDERITE_PATH, sep="\t")
    sid_records = list(zip(sid_df["Siderophore ID"], sid_df["Canonical SMILES"]))
    pos_df, _ = process_records(sid_records, lfc, uncharger, te)
    pos_df["label"] = 1
    pos_ik14 = set(pos_df["inchikey14"])
    print(f"SIDERITE: {len(sid_df)} raw -> {len(pos_df)} standardized unique (InChIKey[:14])")

    # 2. Load & sample COCONUT negatives, separating SIDERITE-rule hidden chelators into PU pool
    with open(COCONUT_PATH, "r") as f:
        coconut_lines = [line.strip().split()[0] for line in f if line.strip()]
    sample_idx = random.sample(range(len(coconut_lines)), min(COCONUT_POOL_SIZE, len(coconut_lines)))
    coc_records = [(f"COCONUT_{i}", coconut_lines[i]) for i in sample_idx]
    neg_pool, pu_pool = process_records(
        coc_records,
        lfc,
        uncharger,
        te,
        exclude_ik14=pos_ik14,
        pos_rule_mols=pos_rule_mols,
        neg_rule_mols=neg_rule_mols,
    )
    neg_pool["label"] = 0
    if len(pu_pool) > 0:
        pu_path = os.path.join(OUT_DIR, "coconut_pu_unlabeled.csv")
        pu_pool.to_csv(pu_path, index=False)
        print(f"Separated {len(pu_pool)} SIDERITE-rule COCONUT hits into PU unlabeled pool: {pu_path}")
    print(f"Clean COCONUT negative pool: {len(neg_pool)} standardized unique")

    n_pos = len(pos_df)
    prop_cols = ["MW", "cLogP", "TPSA", "HBD", "HBA", "RotBonds"]

    # 3. Dataset 1: 1:1 Random Negatives
    neg_rand = neg_pool.sample(n=n_pos, random_state=SEED).reset_index(drop=True)
    df_rand = pd.concat([pos_df, neg_rand], ignore_index=True)
    assert all(Chem.MolFromSmiles(s) is not None for s in df_rand["smiles"]), "Invalid SMILES in random set!"
    rand_path = os.path.join(OUT_DIR, "siderite_vs_coconut_random.csv")
    df_rand.to_csv(rand_path, index=False)
    print(f"Saved {rand_path}: {len(df_rand)} rows ({n_pos} pos, {len(neg_rand)} neg)")

    # 4. Dataset 2: 1:1 Property-Matched Negatives (greedy nearest-neighbor in standardized 6D space)
    scaler = StandardScaler()
    pos_X = scaler.fit_transform(pos_df[prop_cols].values)
    neg_X = scaler.transform(neg_pool[prop_cols].values)

    nn = NearestNeighbors(n_neighbors=50, metric="euclidean")
    nn.fit(neg_X)
    _, indices = nn.kneighbors(pos_X)

    used_neg = set()
    matched_idx = []
    for row_nn in indices:
        chosen = None
        for idx in row_nn:
            if idx not in used_neg:
                chosen = idx
                break
        if chosen is None:
            dists = np.linalg.norm(neg_X - pos_X[len(matched_idx)], axis=1)
            for idx in np.argsort(dists):
                if idx not in used_neg:
                    chosen = int(idx)
                    break
        used_neg.add(chosen)
        matched_idx.append(chosen)

    neg_matched = neg_pool.iloc[matched_idx].reset_index(drop=True)
    df_matched = pd.concat([pos_df, neg_matched], ignore_index=True)
    assert all(Chem.MolFromSmiles(s) is not None for s in df_matched["smiles"]), "Invalid SMILES in matched set!"
    matched_path = os.path.join(OUT_DIR, "siderite_vs_coconut_matched.csv")
    df_matched.to_csv(matched_path, index=False)
    print(f"Saved {matched_path}: {len(df_matched)} rows ({n_pos} pos, {len(neg_matched)} neg)")


if __name__ == "__main__":
    main()
