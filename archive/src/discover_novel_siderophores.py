"""Phase 5: Consensus ML scoring and multi-dentate filtering for novel siderophores."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdMolDescriptors, rdFingerprintGenerator

from predict import CHELATION_PATTERNS, max_tanimoto_batch, standardize_mol

RDLogger.DisableLog("rdApp.*")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
PROC_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def load_known_siderophore_iks() -> set[str]:
    """Build exclusion set of all known siderophore InChIKey[:14]."""
    iks = set()
    ref = np.load(MODELS_DIR / "train_reference.npz")
    for ik, lbl in zip(ref["inchikey14"], ref["labels"]):
        if int(lbl) == 1:
            iks.add(str(ik))
    mibig_path = PROC_DIR / "mibig_hard_benchmark.csv"
    if mibig_path.exists():
        mb = pd.read_csv(mibig_path)
        iks.update(mb[mb["label"] == 1]["inchikey14"].astype(str))
    return iks


def main() -> None:
    known_iks = load_known_siderophore_iks()
    print(f"Known siderophore InChIKey[:14] exclusion set: {len(known_iks)}")

    # 1. Load discovery_pool_npatlas_mibig.csv
    pool_df = pd.read_csv(PROC_DIR / "discovery_pool_npatlas_mibig.csv", low_memory=False)
    pool_df["pool_source"] = pool_df["source_db"].astype(str) if "source_db" in pool_df.columns else "NPAtlas_MIBiG4"

    # 2. Load coconut_tier1_triaged.csv and coconut_pu_unlabeled.csv
    extra_frames = []
    t1_path = RESULTS_DIR / "coconut_tier1_triaged.csv"
    if t1_path.exists():
        t1 = pd.read_csv(t1_path, low_memory=False)
        t1["pool_source"] = "COCONUT_Tier1"
        if "standardized_smiles" in t1.columns and "smiles" not in t1.columns:
            t1["smiles"] = t1["standardized_smiles"]
        if "lotus_name" in t1.columns and "compound_name" not in t1.columns:
            t1["compound_name"] = t1["lotus_name"]
        extra_frames.append(t1)

    pu_path = PROC_DIR / "coconut_pu_unlabeled.csv"
    if pu_path.exists():
        pu = pd.read_csv(pu_path, low_memory=False)
        pu["pool_source"] = "COCONUT_PU"
        extra_frames.append(pu)

    keep_cols = ["pool_source", "smiles", "inchikey14", "compound_name", "organism", "bgc_id", "npaid", "doi"]
    frames = []
    for df_part in [pool_df] + extra_frames:
        part = df_part.copy()
        for c in keep_cols:
            if c not in part.columns:
                part[c] = ""
        frames.append(part[keep_cols])

    all_df = pd.concat(frames, ignore_index=True)
    all_df = all_df.dropna(subset=["smiles"]).copy()

    # Standardize, compute InChIKey[:14], exclude known siderophores, and deduplicate
    bundle = joblib.load(MODELS_DIR / "siderophore_models.joblib")
    ref_ecfp = np.load(MODELS_DIR / "train_reference.npz")["ecfp4"]
    scaler = bundle["scaler"]

    valid_rows = []
    ecfp_list, maccs_list = [], []
    seen_iks = set()

    for _, row in all_df.iterrows():
        mol, can_smi = standardize_mol(str(row["smiles"]))
        if mol is None:
            continue
        ik14 = Chem.MolToInchiKey(mol)[:14]
        if ik14 in known_iks or ik14 in seen_iks:
            continue
        seen_iks.add(ik14)

        fp = MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
        maccs = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)
        ecfp_list.append(fp)
        maccs_list.append(maccs)

        motifs = []
        total_matches = 0
        for mname, pat in CHELATION_PATTERNS.items():
            if pat:
                matches = mol.GetSubstructMatches(pat)
                if matches:
                    motifs.append(mname)
                    total_matches += len(matches)

        n_atoms = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7)
        o_atoms = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 8)

        rec = row.to_dict()
        rec["standardized_smiles"] = can_smi
        rec["inchikey14"] = ik14
        rec["MW"] = round(float(Descriptors.MolWt(mol)), 2)
        rec["TPSA"] = round(float(rdMolDescriptors.CalcTPSA(mol)), 2)
        rec["N_atoms"] = int(n_atoms)
        rec["O_atoms"] = int(o_atoms)
        rec["detected_motifs"] = ";".join(motifs)
        rec["motif_count"] = len(motifs)
        rec["total_motif_hits"] = int(total_matches)
        valid_rows.append(rec)

    res_df = pd.DataFrame(valid_rows)
    ecfp_mat = np.vstack(ecfp_list)
    maccs_mat = np.vstack(maccs_list)
    X = np.hstack([ecfp_mat, maccs_mat]).astype(np.float32)
    X_scaled = scaler.transform(X)

    res_df["max_tanimoto"] = np.round(max_tanimoto_batch(ecfp_mat, ref_ecfp), 4)
    res_df["xgb_cal_prob"] = np.round(bundle["models"]["XGBoost_Calibrated"].predict_proba(X)[:, 1], 4)
    res_df["xgb_prob"] = np.round(bundle["models"]["XGBoost"].predict_proba(X)[:, 1], 4)
    res_df["lr_prob"] = np.round(bundle["models"]["LogisticRegression"].predict_proba(X_scaled)[:, 1], 4)
    res_df["rf_prob"] = np.round(bundle["models"]["RandomForest"].predict_proba(X)[:, 1], 4)
    res_df["consensus_score"] = np.round(
        (res_df["xgb_cal_prob"] + res_df["lr_prob"] + res_df["rf_prob"]) / 3.0, 4
    )
    res_df["sweet_spot"] = (res_df["max_tanimoto"] >= 0.35) & (res_df["max_tanimoto"] <= 0.60)

    # Filter for high-confidence, non-fragment, multi-dentate novel candidates
    filt = res_df[
        (res_df["xgb_cal_prob"] >= 0.80)
        & (res_df["lr_prob"] >= 0.80)
        & (res_df["rf_prob"] >= 0.65)
        & (res_df["max_tanimoto"] >= 0.35)
        & (res_df["max_tanimoto"] <= 0.75)
        & (res_df["MW"] >= 300.0)
        & (res_df["detected_motifs"] != "")
    ].copy()

    # Zero overlap assertion
    assert set(filt["inchikey14"]).isdisjoint(known_iks), "Known siderophore leaked into candidates!"

    filt["is_microbial_bgc"] = filt["pool_source"].isin(["NPAtlas", "MIBiG4"]).astype(int)
    filt["is_multidentate"] = (filt["total_motif_hits"] >= 2).astype(int)
    filt = filt.sort_values(
        by=["is_multidentate", "is_microbial_bgc", "consensus_score", "total_motif_hits", "xgb_cal_prob"],
        ascending=[False, False, False, False, False],
    ).reset_index(drop=True)

    out_path = RESULTS_DIR / "novel_siderophore_candidates.csv"
    filt.to_csv(out_path, index=False)
    print(f"Total unique non-siderophore compounds scored: {len(res_df)}")
    print(f"Filtered novel siderophore candidates: {len(filt)} -> saved to {out_path}")
    print("\nTop 15 Novel Siderophore Candidates:")
    cols_show = [
        "pool_source", "compound_name", "MW", "max_tanimoto", "sweet_spot",
        "xgb_cal_prob", "lr_prob", "rf_prob", "consensus_score", "detected_motifs", "total_motif_hits"
    ]
    print(filt[cols_show].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
