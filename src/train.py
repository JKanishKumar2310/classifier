"""Clean CLI trainer for the binary siderophore vs. non-siderophore SMILES classifier.

Supports either:
  1) A combined labeled CSV (--dataset-csv, defaulting to data/processed/siderite_2025_v2_train.csv)
  2) Separate positive and negative CSVs (--pos-csv + --neg-csv)

Standardizes SMILES via src/predict.py, deduplicates by InChIKey[:14] (with positive
label precedence), featurizes with ECFP4+MACCS+Chelation2D, evaluates 5-fold Butina
cluster (Tc >= 0.6) StratifiedGroupKFold CV, fits LogisticRegression, RandomForest,
XGBoost, and group-calibrated XGBoost_Calibrated, and writes siderophore_models.joblib
+ train_reference.npz to --output-dir.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from predict import standardize_mol
from train_v2 import assemble_matrix, featurize_smiles_df, fit_model_suite

RDLogger.DisableLog("rdApp.*")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_CSV = PROJECT_DIR / "data" / "processed" / "siderite_2025_v2_train.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "models"


def load_and_prepare_records(
    dataset_csv: Path | None,
    pos_csv: Path | None,
    neg_csv: Path | None,
    smiles_col: str,
    label_col: str,
) -> pd.DataFrame:
    """Load input CSV(s), standardize SMILES, and deduplicate by InChIKey[:14]."""
    if pos_csv is not None or neg_csv is not None:
        if pos_csv is None or neg_csv is None:
            raise ValueError("Both --pos-csv and --neg-csv must be provided together.")
        df_pos = pd.read_csv(pos_csv)
        df_neg = pd.read_csv(neg_csv)
        if smiles_col not in df_pos.columns:
            raise ValueError(f"Column '{smiles_col}' not found in {pos_csv}")
        if smiles_col not in df_neg.columns:
            raise ValueError(f"Column '{smiles_col}' not found in {neg_csv}")
        raw_df = pd.concat(
            [
                pd.DataFrame({"smiles": df_pos[smiles_col].astype(str), "label": 1}),
                pd.DataFrame({"smiles": df_neg[smiles_col].astype(str), "label": 0}),
            ],
            ignore_index=True,
        )
    else:
        src_path = dataset_csv if dataset_csv is not None else DEFAULT_DATASET_CSV
        df = pd.read_csv(src_path)
        if smiles_col not in df.columns:
            raise ValueError(f"Column '{smiles_col}' not found in {src_path}")
        if label_col not in df.columns:
            raise ValueError(f"Column '{label_col}' not found in {src_path}")
        raw_df = pd.DataFrame(
            {
                "smiles": df[smiles_col].astype(str),
                "label": df[label_col].astype(int),
            }
        )

    rows = []
    invalid_count = 0
    for raw_smi, lbl in zip(raw_df["smiles"], raw_df["label"]):
        mol, canon = standardize_mol(raw_smi)
        if mol is None:
            invalid_count += 1
            continue
        ik14 = Chem.MolToInchiKey(mol)[:14]
        if not ik14 or len(ik14) < 14:
            invalid_count += 1
            continue
        rows.append({"smiles": canon, "inchikey14": ik14, "label": int(lbl)})

    if invalid_count:
        print(f"Skipped {invalid_count} invalid/unparseable SMILES during standardization.")

    # Positive labels take strict precedence on InChIKey[:14] collisions
    clean_df = (
        pd.DataFrame(rows)
        .sort_values("label", ascending=False)
        .drop_duplicates(subset=["inchikey14"], keep="first")
        .reset_index(drop=True)
    )
    if clean_df["label"].nunique() < 2:
        raise ValueError("Training dataset must contain both positive (1) and negative (0) examples.")
    return clean_df


def run_butina_cv(
    X: np.ndarray,
    y: np.ndarray,
    cluster_ids: np.ndarray,
    models: dict,
) -> pd.DataFrame:
    """Evaluate 5-fold Butina (Tc >= 0.6) StratifiedGroupKFold CV metrics."""
    pos_groups = int(np.unique(cluster_ids[y == 1]).size)
    neg_groups = int(np.unique(cluster_ids[y == 0]).size)
    n_splits = min(5, pos_groups, neg_groups)
    if n_splits < 2:
        raise ValueError("Need at least 2 Butina clusters per class for StratifiedGroupKFold CV.")

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    splits = list(cv.split(X, y, cluster_ids))
    for fold_idx, (tr_idx, te_idx) in enumerate(splits):
        assert set(cluster_ids[tr_idx]).isdisjoint(set(cluster_ids[te_idx])), f"Butina leakage in fold {fold_idx}"

    from sklearn.calibration import CalibratedClassifierCV
    from train_v2 import make_xgb

    rows = []
    for model_name, model_proto in models.items():
        aurocs, praucs, mccs, briers = [], [], [], []
        for tr_idx, te_idx in splits:
            X_tr, X_te = X[tr_idx], X[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]
            if model_name == "LogisticRegression":
                fold_scaler = StandardScaler()
                X_tr = fold_scaler.fit_transform(X_tr)
                X_te = fold_scaler.transform(X_te)
            if model_name == "XGBoost_Calibrated":
                tr_clusters = cluster_ids[tr_idx]
                in_pos = int(np.unique(tr_clusters[y_tr == 1]).size)
                in_neg = int(np.unique(tr_clusters[y_tr == 0]).size)
                in_splits = min(5, in_pos, in_neg)
                if in_splits < 2:
                    continue
                inner_cv = list(
                    StratifiedGroupKFold(n_splits=in_splits, shuffle=True, random_state=42).split(
                        X_tr, y_tr, tr_clusters
                    )
                )
                clf = CalibratedClassifierCV(make_xgb(), method="sigmoid", cv=inner_cv)
            else:
                clf = clone(model_proto)
            clf.fit(X_tr, y_tr)
            prob = clf.predict_proba(X_te)[:, 1]
            pred = (prob >= 0.5).astype(int)
            aurocs.append(roc_auc_score(y_te, prob))
            praucs.append(average_precision_score(y_te, prob))
            mccs.append(matthews_corrcoef(y_te, pred))
            briers.append(brier_score_loss(y_te, prob))
        if not aurocs:
            continue
        rows.append(
            {
                "model": model_name,
                "n_folds": n_splits,
                "AUROC": round(float(np.mean(aurocs)), 4),
                "PR_AUC": round(float(np.mean(praucs)), 4),
                "MCC": round(float(np.mean(mccs)), 4),
                "Brier": round(float(np.mean(briers)), 4),
            }
        )
    return pd.DataFrame(rows)


def train_pipeline(
    dataset_csv: Path | None = None,
    pos_csv: Path | None = None,
    neg_csv: Path | None = None,
    smiles_col: str = "smiles",
    label_col: str = "label",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    skip_cv: bool = False,
) -> tuple[Path, Path, pd.DataFrame | None]:
    """Run standardization, CV evaluation, full-fit training, and save model artifacts."""
    df = load_and_prepare_records(dataset_csv, pos_csv, neg_csv, smiles_col, label_col)
    ecfp4, maccs, chel, cluster_ids = featurize_smiles_df(
        df["smiles"].tolist(), include_chelation_2d=True
    )
    X = assemble_matrix(ecfp4, maccs, chel)
    y = df["label"].to_numpy(dtype=int)

    scaler, models = fit_model_suite(X, y, cluster_ids)

    cv_df = None
    if not skip_cv:
        cv_df = run_butina_cv(X, y, cluster_ids, models)
        print("Butina-Cluster (Tc >= 0.6) StratifiedGroupKFold CV:")
        print(cv_df.to_string(index=False))

    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "feature_type": "ECFP4+MACCS+Chelation2D",
        "model_version": "v2",
        "scaler": scaler,
        "models": models,
        "default_model": "XGBoost",
        "n_train": len(df),
        "n_pos": int(y.sum()),
        "n_neg": int((1 - y).sum()),
    }
    model_path = output_dir / "siderophore_models.joblib"
    ref_path = output_dir / "train_reference.npz"
    joblib.dump(bundle, model_path)
    np.savez_compressed(
        ref_path,
        ecfp4=ecfp4,
        inchikey14=df["inchikey14"].to_numpy(dtype=str),
        labels=y,
    )
    print(f"Saved {model_path} and {ref_path} (n={len(df)}, pos={int(y.sum())}, neg={int((1 - y).sum())}).")
    return model_path, ref_path, cv_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train binary siderophore vs. non-siderophore SMILES classifier (ECFP4+MACCS+Chelation2D)."
    )
    parser.add_argument(
        "--dataset-csv",
        type=Path,
        default=None,
        help=f"Labeled CSV containing SMILES and label columns (default: {DEFAULT_DATASET_CSV}).",
    )
    parser.add_argument("--pos-csv", type=Path, default=None, help="CSV of positive siderophore SMILES.")
    parser.add_argument("--neg-csv", type=Path, default=None, help="CSV of negative non-siderophore SMILES.")
    parser.add_argument("--smiles-col", type=str, default="smiles", help="SMILES column name (default: smiles).")
    parser.add_argument("--label-col", type=str, default="label", help="Label column name for --dataset-csv (default: label).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to write siderophore_models.joblib and train_reference.npz (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument("--skip-cv", action="store_true", help="Skip 5-fold Butina CV evaluation.")
    args = parser.parse_args()

    if args.dataset_csv is not None and (args.pos_csv is not None or args.neg_csv is not None):
        parser.error("Use either --dataset-csv OR --pos-csv + --neg-csv, not both.")

    train_pipeline(
        dataset_csv=args.dataset_csv,
        pos_csv=args.pos_csv,
        neg_csv=args.neg_csv,
        smiles_col=args.smiles_col,
        label_col=args.label_col,
        output_dir=args.output_dir,
        skip_cv=args.skip_cv,
    )


if __name__ == "__main__":
    main()
