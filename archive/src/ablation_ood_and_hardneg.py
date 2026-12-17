"""Phase 4: Empirical OOD threshold sweep (E3) and MIBiG hard-negative ablation (A3/B4)."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from predict import max_tanimoto_batch

RDLogger.DisableLog("rdApp.*")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def featurize(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    ecfp_list, maccs_list = [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            ecfp_list.append(np.zeros(2048, dtype=np.uint8))
            maccs_list.append(np.zeros(167, dtype=np.uint8))
            continue
        ecfp_list.append(MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8))
        maccs_list.append(np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8))
    return np.vstack(ecfp_list), np.vstack(maccs_list)


def compute_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    neg = y_true == 0
    if neg.sum() == 0:
        return 0.0
    return float((y_pred[neg] == 1).sum() / neg.sum())


def run_ood_sweep() -> pd.DataFrame:
    """E3: Sweep max_tanimoto cutoffs on temporal_2025_predictions.csv and unseen MIBiG."""
    temp_df = pd.read_csv(RESULTS_DIR / "temporal_2025_predictions.csv")

    mibig_pred_path = RESULTS_DIR / "mibig_predictions.csv"
    if mibig_pred_path.exists():
        mibig_df = pd.read_csv(mibig_pred_path)
    else:
        mibig_raw = pd.read_csv(DATA_DIR / "mibig_hard_benchmark.csv")
        mibig_df = mibig_raw[mibig_raw["in_siderite_train"] == False].copy()
        bundle = joblib.load(MODELS_DIR / "siderophore_models_2023.joblib")
        ref_ecfp = np.load(MODELS_DIR / "train_reference_2023.npz")["ecfp4"]
        ecfp, maccs = featurize(mibig_df["smiles"].astype(str).tolist())
        X = np.hstack([ecfp, maccs]).astype(np.float32)
        mibig_df["max_tanimoto_2023"] = max_tanimoto_batch(ecfp, ref_ecfp)
        mibig_df["prob_XGBoost"] = bundle["models"]["XGBoost"].predict_proba(X)[:, 1]
        mibig_df["prob_LogisticRegression"] = bundle["models"]["LogisticRegression"].predict_proba(
            bundle["scaler"].transform(X)
        )[:, 1]

    cutoffs = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    rows = []

    datasets = [
        ("Temporal_2025", temp_df, "max_tanimoto_2023", "prob_XGBoost"),
        (
            "MIBiG_Unseen",
            mibig_df,
            "max_tanimoto" if "max_tanimoto" in mibig_df.columns else "max_tanimoto_2023",
            "prob_siderophore" if "prob_siderophore" in mibig_df.columns else "prob_XGBoost",
        ),
    ]

    for ds_name, df, tc_col, prob_col in datasets:
        y = df["label"].to_numpy(dtype=int)
        tc = df[tc_col].to_numpy(dtype=float)
        prob = df[prob_col].to_numpy(dtype=float)

        for c in cutoffs:
            mask = tc >= c
            n_in = int(mask.sum())
            frac = n_in / len(df)
            if n_in == 0 or len(np.unique(y[mask])) < 2:
                rows.append({
                    "dataset": ds_name,
                    "tc_cutoff": c,
                    "n_in_domain": n_in,
                    "in_domain_frac": round(frac, 4),
                    "AUROC": np.nan,
                    "PR_AUC": np.nan,
                    "MCC": np.nan,
                    "FPR": np.nan,
                })
                continue
            y_m, p_m = y[mask], prob[mask]
            pred_m = (p_m >= 0.5).astype(int)
            rows.append({
                "dataset": ds_name,
                "tc_cutoff": c,
                "n_in_domain": n_in,
                "in_domain_frac": round(frac, 4),
                "AUROC": round(roc_auc_score(y_m, p_m), 4),
                "PR_AUC": round(average_precision_score(y_m, p_m), 4),
                "MCC": round(matthews_corrcoef(y_m, pred_m), 4),
                "FPR": round(compute_fpr(y_m, pred_m), 4),
            })

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "ood_threshold_sweep.csv", index=False)
    print("E3 OOD Threshold Sweep:")
    print(out.to_string(index=False))
    return out


def run_hardneg_ablation() -> pd.DataFrame:
    """A3/B4: Baseline COCONUT-only vs COCONUT + NPBDetect_train microbial hard negatives."""
    base_df = pd.read_csv(DATA_DIR / "siderite_vs_coconut_matched.csv")
    mibig_df = pd.read_csv(DATA_DIR / "mibig_hard_benchmark.csv")
    temp_df = pd.read_csv(DATA_DIR / "siderite_2025_temporal_test.csv")

    npb_train_neg = mibig_df[
        (mibig_df["npb_split"] == "NPBDetect_train") & (mibig_df["label"] == 0)
    ].copy()
    npb_test = mibig_df[
        (mibig_df["npb_split"] == "NPBDetect_test") & (mibig_df["in_siderite_train"] == False)
    ].copy()

    # Ensure zero InChIKey[:14] overlap between training and test sets
    test_iks = set(npb_test["inchikey14"].astype(str)) | set(temp_df["inchikey14"].astype(str))
    npb_train_neg = npb_train_neg[~npb_train_neg["inchikey14"].astype(str).isin(test_iks)].copy()

    base_train = base_df[~base_df["inchikey14"].astype(str).isin(test_iks)].copy()
    aug_train = pd.concat(
        [
            base_train[["smiles", "inchikey14", "label"]],
            npb_train_neg[["smiles", "inchikey14", "label"]],
        ],
        ignore_index=True,
    ).drop_duplicates(subset=["inchikey14"])

    assert set(aug_train["inchikey14"].astype(str)).isdisjoint(test_iks), "Leakage detected!"

    X_base, maccs_base = featurize(base_train["smiles"].astype(str).tolist())
    X_base_full = np.hstack([X_base, maccs_base]).astype(np.float32)
    y_base = base_train["label"].to_numpy(dtype=int)

    X_aug, maccs_aug = featurize(aug_train["smiles"].astype(str).tolist())
    X_aug_full = np.hstack([X_aug, maccs_aug]).astype(np.float32)
    y_aug = aug_train["label"].to_numpy(dtype=int)

    X_npb_te, m_npb_te = featurize(npb_test["smiles"].astype(str).tolist())
    X_npb_te_full = np.hstack([X_npb_te, m_npb_te]).astype(np.float32)
    y_npb_te = npb_test["label"].to_numpy(dtype=int)

    X_tmp_te, m_tmp_te = featurize(temp_df["smiles"].astype(str).tolist())
    X_tmp_te_full = np.hstack([X_tmp_te, m_tmp_te]).astype(np.float32)
    y_tmp_te = temp_df["label"].to_numpy(dtype=int)

    rows = []
    for train_name, X_tr, y_tr in [
        ("Baseline_COCONUT_only", X_base_full, y_base),
        ("Augmented_COCONUT_plus_NPBDetect_train", X_aug_full, y_aug),
    ]:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)

        lr = LogisticRegression(max_iter=2000, C=0.5, random_state=42).fit(X_tr_s, y_tr)
        xgb = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=2.0, eval_metric="logloss", random_state=42, n_jobs=4,
        ).fit(X_tr, y_tr)

        for mname, clf, use_scaler in [("LogisticRegression", lr, True), ("XGBoost", xgb, False)]:
            for eval_name, X_ev, y_ev in [
                ("NPBDetect_test_unseen", X_npb_te_full, y_npb_te),
                ("Temporal_2025_test", X_tmp_te_full, y_tmp_te),
            ]:
                X_in = scaler.transform(X_ev) if use_scaler else X_ev
                prob = clf.predict_proba(X_in)[:, 1]
                pred = (prob >= 0.5).astype(int)
                rows.append({
                    "training_set": train_name,
                    "n_train": len(y_tr),
                    "model": mname,
                    "eval_set": eval_name,
                    "n_eval": len(y_ev),
                    "n_pos_eval": int(y_ev.sum()),
                    "AUROC": round(roc_auc_score(y_ev, prob), 4),
                    "PR_AUC": round(average_precision_score(y_ev, prob), 4),
                    "MCC": round(matthews_corrcoef(y_ev, pred), 4),
                    "FPR": round(compute_fpr(y_ev, pred), 4),
                })

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "mibig_hardneg_ablation.csv", index=False)
    print("\nA3/B4 MIBiG Hard-Negative Training Ablation:")
    print(out.to_string(index=False))
    return out


def main() -> None:
    run_ood_sweep()
    run_hardneg_ablation()


if __name__ == "__main__":
    main()
