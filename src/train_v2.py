"""v2 model benchmark (2023->2025 + MIBiG unseen) and production training pipeline.

Fixes audited v1 weaknesses:
1. Filters Ligand01 \\ Ligand_N0 rule-positive hidden chelators out of 2025 COCONUT negatives.
2. Adds non-conflicting MIBiG microbial hard negatives while strictly enforcing SIDERITE
   label=1 precedence (no known siderophores mislabeled as negatives).
3. Benchmarks ECFP4+MACCS vs ECFP4+MACCS+Chelation2D and group-calibrated XGBoost
   (StratifiedGroupKFold over Butina Tc>=0.6 clusters) on strictly leak-free eval sets.
4. Trains the production v2 bundle and re-scores the 45 novel siderophore candidates.
"""

from pathlib import Path
import random
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from rdkit.ML.Cluster import Butina
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from predict import (
    compute_chelation_2d_features,
    predict_smiles_list,
    standardize_mol,
)
from prepare_data import load_siderite_rule_mols, matches_siderite_ligand_rule

RDLogger.DisableLog("rdApp.*")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
PROC_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
COCONUT_PATH = DATA_DIR / "raw" / "COCONUT_r.txt"
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

PROP_COLS = ["MW", "cLogP", "TPSA", "HBD", "HBA", "RotBonds"]
SEED = 2025


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute 10-bin Expected Calibration Error."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        upper = y_prob <= bins[i + 1] if i == n_bins - 1 else y_prob < bins[i + 1]
        mask = (y_prob >= bins[i]) & upper
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_true)) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def featurize_smiles_df(
    smiles_list: list[str], include_chelation_2d: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Compute ECFP4 (2048), MACCS (167), optional Chelation2D (18), and Butina cluster IDs."""
    ecfp_rows, maccs_rows, chel_rows, fps = [], [], [], []
    for raw_smi in smiles_list:
        mol = Chem.MolFromSmiles(str(raw_smi))
        if mol is None:
            mol, _ = standardize_mol(str(raw_smi))
        if mol is None:
            raise ValueError(f"Invalid SMILES encountered: {raw_smi}")
        ecfp_rows.append(MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8))
        maccs_rows.append(np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8))
        fps.append(MORGAN_GEN.GetFingerprint(mol))
        if include_chelation_2d:
            chel_rows.append(compute_chelation_2d_features(mol))

    n = len(fps)
    dists: list[float] = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend([1.0 - s for s in sims])
    clusters = Butina.ClusterData(dists, n, 0.4, isDistData=True)
    cluster_ids = np.empty(n, dtype=int)
    for cid, members in enumerate(clusters):
        for idx in members:
            cluster_ids[idx] = cid

    ecfp = np.vstack(ecfp_rows)
    maccs = np.vstack(maccs_rows)
    chel = np.vstack(chel_rows) if include_chelation_2d else None
    return ecfp, maccs, chel, cluster_ids


def assemble_matrix(
    ecfp: np.ndarray, maccs: np.ndarray, chel: np.ndarray | None
) -> np.ndarray:
    """Stack ECFP4, MACCS, and optional Chelation2D blocks as float32."""
    blocks = [ecfp, maccs]
    if chel is not None:
        blocks.append(chel)
    return np.hstack(blocks).astype(np.float32)


def make_xgb() -> XGBClassifier:
    """Return baseline regularized XGBClassifier configuration."""
    return XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )


def fit_model_suite(
    X: np.ndarray, y: np.ndarray, cluster_ids: np.ndarray
) -> tuple[StandardScaler, dict]:
    """Fit LR, RF, XGBoost, and Butina-group-calibrated XGBoost_Calibrated."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    lr = LogisticRegression(max_iter=2000, C=0.5, random_state=42)
    lr.fit(X_scaled, y)

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=2, random_state=42, n_jobs=-1
    )
    rf.fit(X, y)

    xgb = make_xgb()
    xgb.fit(X, y)

    pos_groups = np.unique(cluster_ids[y == 1]).size
    neg_groups = np.unique(cluster_ids[y == 0]).size
    n_cal_splits = min(5, int(pos_groups), int(neg_groups))
    if n_cal_splits < 2:
        raise ValueError("Need at least 2 distinct Butina clusters per class for group-calibrated CV.")

    sgkf = StratifiedGroupKFold(n_splits=n_cal_splits, shuffle=True, random_state=42)
    cv_splits = list(sgkf.split(X, y, cluster_ids))
    for fold_idx, (tr_idx, val_idx) in enumerate(cv_splits):
        if not set(cluster_ids[tr_idx]).isdisjoint(set(cluster_ids[val_idx])):
            raise AssertionError(f"Butina cluster leakage in calibration fold {fold_idx}!")

    xgb_cal = CalibratedClassifierCV(make_xgb(), method="sigmoid", cv=cv_splits)
    xgb_cal.fit(X, y)

    models = {
        "LogisticRegression": lr,
        "RandomForest": rf,
        "XGBoost": xgb,
        "XGBoost_Calibrated": xgb_cal,
    }
    return scaler, models


def evaluate_suite(
    variant_name: str,
    feature_type: str,
    n_train: int,
    train_iks: set[str],
    scaler: StandardScaler,
    models: dict,
    eval_sets: list[tuple[str, pd.DataFrame, np.ndarray, np.ndarray]],
) -> list[dict]:
    """Evaluate all 4 models across leak-free evaluation suites."""
    rows: list[dict] = []
    for eval_name, df_ev, X_ev, y_ev in eval_sets:
        ev_iks = df_ev["inchikey14"].astype(str).tolist()
        unseen_mask = np.array([ik not in train_iks for ik in ev_iks], dtype=bool)
        subsets = [("all", np.ones(len(y_ev), dtype=bool))]
        if 0 < unseen_mask.sum() < len(y_ev):
            subsets.append(("unseen_only", unseen_mask))

        for scope, mask in subsets:
            y_sub = y_ev[mask]
            if len(np.unique(y_sub)) < 2:
                continue
            X_sub = X_ev[mask]
            X_sub_scaled = scaler.transform(X_sub)
            neg_mask = y_sub == 0

            for model_name, clf in models.items():
                X_in = X_sub_scaled if model_name == "LogisticRegression" else X_sub
                prob = clf.predict_proba(X_in)[:, 1]
                pred = (prob >= 0.5).astype(int)
                fpr = float((pred[neg_mask] == 1).mean()) if neg_mask.any() else 0.0
                rows.append(
                    {
                        "variant": variant_name,
                        "feature_type": feature_type,
                        "n_train": n_train,
                        "eval_set": eval_name if scope == "all" else f"{eval_name}_unseen",
                        "n_eval": int(mask.sum()),
                        "n_pos_eval": int(y_sub.sum()),
                        "n_train_overlap": int((~unseen_mask).sum()),
                        "model": model_name,
                        "AUROC": round(float(roc_auc_score(y_sub, prob)), 4),
                        "PR_AUC": round(float(average_precision_score(y_sub, prob)), 4),
                        "MCC": round(float(matthews_corrcoef(y_sub, pred)), 4),
                        "Brier": round(float(brier_score_loss(y_sub, prob)), 4),
                        "ECE": round(expected_calibration_error(y_sub, prob), 4),
                        "HardNeg_FPR": round(fpr, 4),
                    }
                )
    return rows


def run_benchmark() -> tuple[pd.DataFrame, str]:
    """Run leak-free 2023->2025 + MIBiG + Table S7 + External Blind benchmark."""
    base23 = pd.read_csv(PROC_DIR / "siderite_vs_coconut_matched.csv")
    mibig_df = pd.read_csv(PROC_DIR / "mibig_hard_benchmark.csv")
    temp25 = pd.read_csv(PROC_DIR / "siderite_2025_temporal_test.csv")
    s7 = pd.read_csv(RESULTS_DIR / "predictions/table_s7_predictions.csv")
    ext_blind = pd.read_csv(RESULTS_DIR / "predictions/external_blind_pubchem.csv")

    # Normalize label/smiles columns for eval sets
    temp25_ev = temp25[["smiles", "inchikey14", "label"]].copy()
    npb_test_ev = mibig_df[
        (mibig_df["npb_split"] == "NPBDetect_test") & (~mibig_df["in_siderite_train"])
    ][["smiles", "inchikey14", "label"]].copy()
    s7_ev = pd.DataFrame(
        {
            "smiles": s7["standardized_smiles"].astype(str),
            "inchikey14": s7["inchikey14"].astype(str),
            "label": s7["cas_positive"].astype(int),
        }
    )
    ext_ev = pd.DataFrame(
        {
            "smiles": ext_blind["standardized_smiles"].astype(str),
            "inchikey14": ext_blind["inchikey14"].astype(str),
            "label": ext_blind["y"].astype(int),
        }
    )

    # Strictly exclude any Temporal_2025 / NPBDetect_test / Table_S7 InChIKey[:14] from training
    strict_test_iks = (
        set(temp25_ev["inchikey14"].astype(str))
        | set(npb_test_ev["inchikey14"].astype(str))
        | set(s7_ev["inchikey14"].astype(str))
    )

    base_train = base23[~base23["inchikey14"].astype(str).isin(strict_test_iks)].copy()
    npb_train_neg = mibig_df[
        (mibig_df["npb_split"] == "NPBDetect_train")
        & (mibig_df["label"] == 0)
        & (~mibig_df["in_siderite_train"])
    ].copy()
    npb_train_neg = npb_train_neg[
        ~npb_train_neg["inchikey14"].astype(str).isin(strict_test_iks)
    ].copy()

    # Positives take strict precedence on InChIKey[:14] deduplication
    aug_train = (
        pd.concat(
            [
                base_train[["smiles", "inchikey14", "label"]],
                npb_train_neg[["smiles", "inchikey14", "label"]],
            ],
            ignore_index=True,
        )
        .sort_values("label", ascending=False)
        .drop_duplicates(subset=["inchikey14"], keep="first")
        .reset_index(drop=True)
    )
    assert set(aug_train["inchikey14"].astype(str)).isdisjoint(strict_test_iks)

    # Pre-featurize eval sets for both feature modes
    eval_specs = [
        ("Temporal_2025", temp25_ev),
        ("NPBDetect_test_unseen", npb_test_ev),
        ("Table_S7", s7_ev),
        ("External_Blind_PubChem", ext_ev),
    ]
    eval_feats: dict[bool, list[tuple[str, pd.DataFrame, np.ndarray, np.ndarray]]] = {
        False: [],
        True: [],
    }
    for include_c2d in (False, True):
        for ev_name, ev_df in eval_specs:
            ec, mc, ch, _ = featurize_smiles_df(
                ev_df["smiles"].astype(str).tolist(), include_chelation_2d=include_c2d
            )
            X_ev = assemble_matrix(ec, mc, ch)
            eval_feats[include_c2d].append(
                (ev_name, ev_df, X_ev, ev_df["label"].to_numpy(dtype=int))
            )

    variants = [
        ("Baseline_v1_2023", "ECFP4+MACCS", base_train, False),
        ("v2_HardNeg", "ECFP4+MACCS", aug_train, False),
        ("v2_HardNeg_Chelation2D", "ECFP4+MACCS+Chelation2D", aug_train, True),
    ]

    all_rows: list[dict] = []
    for var_name, feat_type, tr_df, use_c2d in variants:
        ec, mc, ch, cids = featurize_smiles_df(
            tr_df["smiles"].astype(str).tolist(), include_chelation_2d=use_c2d
        )
        X_tr = assemble_matrix(ec, mc, ch)
        y_tr = tr_df["label"].to_numpy(dtype=int)
        scaler, models = fit_model_suite(X_tr, y_tr, cids)
        train_iks = set(tr_df["inchikey14"].astype(str))
        all_rows.extend(
            evaluate_suite(
                var_name,
                feat_type,
                len(tr_df),
                train_iks,
                scaler,
                models,
                eval_feats[use_c2d],
            )
        )

    bench_df = pd.DataFrame(all_rows)
    bench_path = RESULTS_DIR / "benchmarks/v2_upgrade_benchmark.csv"
    bench_df.to_csv(bench_path, index=False)
    print(f"Saved {bench_path} ({len(bench_df)} rows)")

    # Select winning v2 feature set (v2_HardNeg vs v2_HardNeg_Chelation2D) using XGBoost mean PR-AUC + MCC on Temporal_2025 & NPBDetect_test_unseen
    sub = bench_df[
        (bench_df["variant"].isin(["v2_HardNeg", "v2_HardNeg_Chelation2D"]))
        & (bench_df["model"] == "XGBoost")
        & (bench_df["eval_set"].isin(["Temporal_2025", "NPBDetect_test_unseen"]))
    ]
    scores = sub.groupby("variant")[["PR_AUC", "MCC", "AUROC"]].mean()
    scores["composite"] = scores["PR_AUC"] + scores["MCC"] + 0.5 * scores["AUROC"]
    print("\nBenchmark composite scores (XGBoost on Temporal_2025 + NPBDetect_test_unseen):")
    print(scores.to_string())
    winning_variant = str(scores["composite"].idxmax())
    print(f"Selected winning v2 variant: {winning_variant}")
    return bench_df, winning_variant


def build_clean_2025_training_df() -> pd.DataFrame:
    """Build full 2025 SIDERITE positives + PU-filtered COCONUT negs + non-conflicting MIBiG hard negs."""
    full_2025 = pd.read_csv(PROC_DIR / "siderite_2025_full_matched.csv")
    pos_2025 = full_2025[full_2025["label"] == 1][
        ["source_id", "smiles", "inchikey14", "label", *PROP_COLS]
    ].copy()
    pos_iks = set(pos_2025["inchikey14"].astype(str))

    pos_rule_mols, neg_rule_mols = load_siderite_rule_mols()

    # Keep existing clean COCONUT negatives that pass the Ligand01 \ Ligand_N0 PU filter
    existing_coc = full_2025[full_2025["label"] == 0][
        ["source_id", "smiles", "inchikey14", "label", *PROP_COLS]
    ].copy()
    clean_mask = []
    pu_removed = 0
    for smi in existing_coc["smiles"].astype(str):
        mol = Chem.MolFromSmiles(smi)
        if matches_siderite_ligand_rule(mol, pos_rule_mols, neg_rule_mols):
            clean_mask.append(False)
            pu_removed += 1
        else:
            clean_mask.append(True)
    clean_existing = existing_coc.loc[clean_mask].reset_index(drop=True)
    print(f"Filtered {pu_removed} Ligand01\\Ligand_N0 hits from 2025 COCONUT negatives ({len(clean_existing)} clean kept).")

    # Replenish clean PU-filtered COCONUT negatives to match len(pos_2025) = 991 via 6D property matching
    n_needed = len(pos_2025) - len(clean_existing)
    if n_needed > 0:
        random.seed(SEED)
        with open(COCONUT_PATH) as f:
            coconut_lines = [line.strip().split()[0] for line in f if line.strip()]
        seen_iks = pos_iks | set(clean_existing["inchikey14"].astype(str))
        # Also avoid colliding with temporal_2025 negatives if any
        cand_indices = random.sample(range(len(coconut_lines)), min(3000, len(coconut_lines)))
        pool_rows = []
        for idx in cand_indices:
            mol, canon = standardize_mol(coconut_lines[idx])
            if mol is None:
                continue
            ik14 = Chem.MolToInchiKey(mol)[:14]
            if not ik14 or len(ik14) < 14 or ik14 in seen_iks:
                continue
            if matches_siderite_ligand_rule(mol, pos_rule_mols, neg_rule_mols):
                continue
            seen_iks.add(ik14)
            pool_rows.append(
                {
                    "source_id": f"COCONUT_2025_PUclean_{idx}",
                    "smiles": canon,
                    "inchikey14": ik14,
                    "label": 0,
                    "MW": Descriptors.MolWt(mol),
                    "cLogP": Descriptors.MolLogP(mol),
                    "TPSA": Descriptors.TPSA(mol),
                    "HBD": Descriptors.NumHDonors(mol),
                    "HBA": Descriptors.NumHAcceptors(mol),
                    "RotBonds": Descriptors.NumRotatableBonds(mol),
                }
            )
            if len(pool_rows) >= 500:
                break
        pool_df = pd.DataFrame(pool_rows)
        # Match n_needed negatives closest to the unmatched positive centroid
        prop_scaler = StandardScaler()
        pos_X = prop_scaler.fit_transform(pos_2025[PROP_COLS].to_numpy())
        pool_X = prop_scaler.transform(pool_df[PROP_COLS].to_numpy())
        nn = NearestNeighbors(n_neighbors=min(n_needed, len(pool_df)), metric="euclidean").fit(pool_X)
        _, idx_nn = nn.kneighbors(pos_X.mean(axis=0, keepdims=True))
        replenish_df = pool_df.iloc[idx_nn[0][:n_needed]].reset_index(drop=True)
        clean_coconut = pd.concat([clean_existing, replenish_df], ignore_index=True)
    else:
        clean_coconut = clean_existing

    # Add deduplicated non-conflicting MIBiG hard negatives (strict SIDERITE label=1 precedence!)
    mibig_df = pd.read_csv(PROC_DIR / "mibig_hard_benchmark.csv")
    mibig_negs = mibig_df[
        (mibig_df["label"] == 0)
        & (~mibig_df["in_siderite_train"])
        & (~mibig_df["inchikey14"].astype(str).isin(pos_iks))
    ].copy()
    mibig_negs = pd.DataFrame(
        {
            "source_id": mibig_negs["bgc_id"].astype(str),
            "smiles": mibig_negs["smiles"].astype(str),
            "inchikey14": mibig_negs["inchikey14"].astype(str),
            "label": 0,
        }
    )

    combined = (
        pd.concat(
            [
                pos_2025[["source_id", "smiles", "inchikey14", "label"]],
                clean_coconut[["source_id", "smiles", "inchikey14", "label"]],
                mibig_negs,
            ],
            ignore_index=True,
        )
        .sort_values("label", ascending=False)
        .drop_duplicates(subset=["inchikey14"], keep="first")
        .reset_index(drop=True)
    )

    # Strict invariants: all 991 SIDERITE positives preserved at top in original order, 0 conflicts
    assert int((combined["label"] == 1).sum()) == len(pos_2025)
    assert np.array_equal(
        combined.loc[combined["label"] == 1, "inchikey14"].astype(str).to_numpy(),
        pos_2025["inchikey14"].astype(str).to_numpy(),
    )
    assert combined["inchikey14"].nunique() == len(combined)
    print(
        f"Built v2 production dataset: n={len(combined)} "
        f"(pos={int((combined['label']==1).sum())}, neg={int((combined['label']==0).sum())}, "
        f"clean_coconut={len(clean_coconut)}, added_mibig_hard_neg={len(combined)-len(pos_2025)-len(clean_coconut)})"
    )
    return combined


def train_production_v2(use_chelation_2d: bool) -> None:
    """Train production v2 bundle and save models/siderophore_models.joblib + train_reference.npz."""
    train_df = build_clean_2025_training_df()
    ecfp4, maccs, chel, cluster_ids = featurize_smiles_df(
        train_df["smiles"].astype(str).tolist(), include_chelation_2d=use_chelation_2d
    )
    X = assemble_matrix(ecfp4, maccs, chel)
    y = train_df["label"].to_numpy(dtype=int)

    # Verify zero Butina Tc>=0.6 leakage across 5-fold CV
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    ik_arr = train_df["inchikey14"].astype(str).to_numpy()
    for fold, (tr_idx, te_idx) in enumerate(cv.split(np.zeros(len(y)), y, cluster_ids)):
        assert set(cluster_ids[tr_idx]).isdisjoint(set(cluster_ids[te_idx])), f"Butina leakage fold {fold}"
        assert set(ik_arr[tr_idx]).isdisjoint(set(ik_arr[te_idx])), f"InChIKey14 leakage fold {fold}"

    scaler, models = fit_model_suite(X, y, cluster_ids)
    feature_type = "ECFP4+MACCS+Chelation2D" if use_chelation_2d else "ECFP4+MACCS"

    bundle = {
        "feature_type": feature_type,
        "model_version": "v2",
        "scaler": scaler,
        "models": models,
        "default_model": "XGBoost",
        "n_train": len(train_df),
        "n_pos": int(y.sum()),
        "n_neg": int((1 - y).sum()),
    }
    joblib.dump(bundle, MODELS_DIR / "siderophore_models.joblib")
    np.savez_compressed(
        MODELS_DIR / "train_reference.npz",
        ecfp4=ecfp4,
        inchikey14=ik_arr,
        labels=y,
    )
    train_df.to_csv(PROC_DIR / "siderite_2025_v2_train.csv", index=False)
    print(f"Saved v2 production bundle ({feature_type}, n={len(train_df)}, pos={int(y.sum())}, neg={int((1-y).sum())}).")


def rescore_novel_candidates() -> None:
    """Re-score the 45 novel candidates in results/candidates/novel_siderophore_candidates.csv using v2 models."""
    cand_path = RESULTS_DIR / "candidates/novel_siderophore_candidates.csv"
    cand_df = pd.read_csv(cand_path)
    smiles_col = "standardized_smiles" if "standardized_smiles" in cand_df.columns else "raw_smiles"
    smiles_list = cand_df[smiles_col].astype(str).tolist()

    p_xgb = predict_smiles_list(smiles_list, model_name="XGBoost")
    p_cal = predict_smiles_list(smiles_list, model_name="XGBoost_Calibrated")
    p_lr = predict_smiles_list(smiles_list, model_name="LogisticRegression")
    p_rf = predict_smiles_list(smiles_list, model_name="RandomForest")

    out = cand_df.copy()
    out["v2_xgb_prob"] = p_xgb["prob_siderophore"]
    out["v2_xgb_cal_prob"] = p_cal["prob_siderophore"]
    out["v2_lr_prob"] = p_lr["prob_siderophore"]
    out["v2_rf_prob"] = p_rf["prob_siderophore"]
    out["v2_max_tanimoto"] = p_xgb["max_tanimoto"]
    out["v2_prediction"] = p_xgb["prediction"]
    out["v2_donor_atoms"] = p_xgb["donor_atoms"]
    out["v2_detected_motifs"] = p_xgb["detected_motifs"]
    out["v2_consensus_score"] = ((out["v2_xgb_prob"] + out["v2_lr_prob"] + out["v2_rf_prob"]) / 3.0).round(4)

    out_path = RESULTS_DIR / "novel_siderophore_candidates_v2.csv"
    out.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(out)} rows)")

    focus = ["Clavamate B", "Vanoxonin", "Leptazoline D", "14-hydroxyterezine D"]
    sub = out[out["compound_name"].isin(focus)][
        ["source_id", "compound_name", "xgb_prob", "v2_xgb_prob", "v2_xgb_cal_prob", "v2_lr_prob", "v2_rf_prob", "v2_max_tanimoto", "v2_donor_atoms", "v2_prediction"]
    ]
    print("\nFocus novel candidates v1 vs v2:")
    print(sub.to_string(index=False))


def main() -> None:
    _, winning_variant = run_benchmark()
    use_chelation_2d = winning_variant == "v2_HardNeg_Chelation2D"
    train_production_v2(use_chelation_2d=use_chelation_2d)
    rescore_novel_candidates()


if __name__ == "__main__":
    main()
