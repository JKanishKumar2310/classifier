"""Benchmark calibration, prevalence prior shift, consensus ensembles, PU weighting, and LOCO regularization.

Evaluates improvements over the v2 baseline on ECFP4+MACCS+Chelation2D using the exact
leak-free splits from src/train_v2.py and the STRICT_ALL_Hydroxamate LOCO protocol from
src/stress_test_and_interpret.py without modifying models/siderophore_models.joblib.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from train_v2 import (
    DATA_DIR,
    PROC_DIR,
    RESULTS_DIR,
    assemble_matrix,
    expected_calibration_error,
    featurize_smiles_df,
    make_xgb,
)

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
PROB_EPS = 1e-6


def make_xgb_loco_regularized() -> XGBClassifier:
    """Return LOCO-regularized XGBoost that suppresses bit memorization via strong feature subsampling."""
    return XGBClassifier(
        n_estimators=350,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.20,
        min_child_weight=4,
        reg_lambda=5.0,
        reg_alpha=1.0,
        eval_metric="logloss",
        random_state=SEED,
        n_jobs=-1,
    )


def build_base_estimators(regime: str) -> dict[str, object]:
    """Build LR, RF, and XGBoost estimators for standard or LOCO-regularized regimes."""
    if "LOCO_Reg" in regime:
        return {
            "LogisticRegression": LogisticRegression(max_iter=2000, C=0.1, random_state=SEED),
            "RandomForest": RandomForestClassifier(
                n_estimators=300,
                max_depth=10,
                min_samples_leaf=3,
                max_features="sqrt",
                random_state=SEED,
                n_jobs=-1,
            ),
            "XGBoost": make_xgb_loco_regularized(),
        }
    return {
        "LogisticRegression": LogisticRegression(max_iter=2000, C=0.5, random_state=SEED),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=2,
            random_state=SEED,
            n_jobs=-1,
        ),
        "XGBoost": make_xgb(),
    }


def load_leak_free_datasets() -> tuple[
    pd.DataFrame,
    list[tuple[str, pd.DataFrame, np.ndarray, np.ndarray]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Load exact v2 aug_train and leak-free evaluation suites with ECFP4+MACCS+Chelation2D."""
    base23 = pd.read_csv(PROC_DIR / "siderite_vs_coconut_matched.csv")
    mibig_df = pd.read_csv(PROC_DIR / "mibig_hard_benchmark.csv")
    temp25 = pd.read_csv(PROC_DIR / "siderite_2025_temporal_test.csv")
    s7 = pd.read_csv(RESULTS_DIR / "table_s7_predictions.csv")
    ext_blind = pd.read_csv(RESULTS_DIR / "external_blind_pubchem.csv")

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

    strict_test_iks = (
        set(temp25_ev["inchikey14"].astype(str))
        | set(npb_test_ev["inchikey14"].astype(str))
        | set(s7_ev["inchikey14"].astype(str))
    )

    base_train = base23[~base23["inchikey14"].astype(str).isin(strict_test_iks)].copy()
    base_train["neg_source"] = np.where(base_train["label"] == 1, "SIDERITE", "COCONUT")

    npb_train_neg = mibig_df[
        (mibig_df["npb_split"] == "NPBDetect_train")
        & (mibig_df["label"] == 0)
        & (~mibig_df["in_siderite_train"])
    ].copy()
    npb_train_neg = npb_train_neg[
        ~npb_train_neg["inchikey14"].astype(str).isin(strict_test_iks)
    ].copy()
    npb_train_neg = npb_train_neg.rename(columns={"bgc_id": "source_id"})
    npb_train_neg["neg_source"] = "MIBiG_HardNeg"

    aug_train = (
        pd.concat(
            [
                base_train[["source_id", "smiles", "inchikey14", "label", "neg_source"]],
                npb_train_neg[["source_id", "smiles", "inchikey14", "label", "neg_source"]],
            ],
            ignore_index=True,
        )
        .sort_values("label", ascending=False)
        .drop_duplicates(subset=["inchikey14"], keep="first")
        .reset_index(drop=True)
    )
    assert set(aug_train["inchikey14"].astype(str)).isdisjoint(strict_test_iks)
    train_iks = set(aug_train["inchikey14"].astype(str))

    ec_tr, mc_tr, ch_tr, cids_tr = featurize_smiles_df(
        aug_train["smiles"].astype(str).tolist(), include_chelation_2d=True
    )
    X_tr = assemble_matrix(ec_tr, mc_tr, ch_tr)
    y_tr = aug_train["label"].to_numpy(dtype=int)
    is_coc_neg = (aug_train["neg_source"] == "COCONUT").to_numpy(dtype=bool)

    eval_specs = [
        ("Temporal_2025", temp25_ev),
        ("NPBDetect_test_unseen", npb_test_ev),
        ("Table_S7", s7_ev),
        ("External_Blind_PubChem", ext_ev),
        (
            "External_Blind_PubChem_unseen",
            ext_ev[~ext_ev["inchikey14"].astype(str).isin(train_iks)].reset_index(drop=True),
        ),
    ]
    eval_sets: list[tuple[str, pd.DataFrame, np.ndarray, np.ndarray]] = []
    for ev_name, ev_df in eval_specs:
        ec_ev, mc_ev, ch_ev, _ = featurize_smiles_df(
            ev_df["smiles"].astype(str).tolist(), include_chelation_2d=True
        )
        X_ev = assemble_matrix(ec_ev, mc_ev, ch_ev)
        y_ev = ev_df["label"].to_numpy(dtype=int)
        eval_sets.append((ev_name, ev_df, X_ev, y_ev))

    return aug_train, eval_sets, X_tr, y_tr, cids_tr, is_coc_neg


def build_loco_hydroxamate_split(
    aug_train: pd.DataFrame,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    cids_tr: np.ndarray,
    is_coc_neg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct STRICT_ALL_Hydroxamate LOCO split matching stress_test_and_interpret.py."""
    raw = pd.read_csv(DATA_DIR / "Sid_tmap20230306.csv", sep="\t")
    id_to_row = raw.set_index("Siderophore ID")
    has_hdx = aug_train["source_id"].map(
        lambda sid: float(id_to_row.loc[sid, "Hydroxamate"]) > 0 if sid in id_to_row.index else False
    ).to_numpy(dtype=bool)

    rng = np.random.default_rng(SEED)
    neg_idx = np.where(y_tr == 0)[0]
    neg_perm = rng.permutation(neg_idx)
    test_pos_idx = np.where((y_tr == 1) & has_hdx)[0]
    train_pos_idx = np.where((y_tr == 1) & (~has_hdx))[0]
    n_test_pos = len(test_pos_idx)

    tr_idx = np.concatenate([train_pos_idx, neg_perm[n_test_pos:]])
    te_idx = np.concatenate([test_pos_idx, neg_perm[:n_test_pos]])
    return (
        X_tr[tr_idx],
        y_tr[tr_idx],
        cids_tr[tr_idx],
        is_coc_neg[tr_idx],
        X_tr[te_idx],
        y_tr[te_idx],
    )


def compute_elkan_noto_weights(
    X: np.ndarray,
    y: np.ndarray,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    is_coc_neg: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute Elkan-Noto PU sample weights on unlabeled COCONUT negatives + class balancing.

    1) Fit 5-fold Butina-grouped OOF XGBoost to estimate c = P(s=1 | y=1).
    2) Downweight unlabeled COCONUT negatives by 1 - w_pos(x), keeping MIBiG hard negatives at 1.0.
    3) Balance positive weight sum to equal negative weight sum (effective prior = 0.50).
    """
    oof_pu = np.zeros(len(y), dtype=float)
    for tr_i, va_i in cv_splits:
        clf = make_xgb()
        clf.fit(X[tr_i], y[tr_i])
        oof_pu[va_i] = clf.predict_proba(X[va_i])[:, 1]

    c_pu = float(np.clip(oof_pu[y == 1].mean(), 0.05, 0.999))
    sw = np.ones(len(y), dtype=float)
    if is_coc_neg.any():
        g_coc = np.clip(oof_pu[is_coc_neg], 1e-4, 1.0 - 1e-4)
        w_pos_coc = np.clip(((1.0 - c_pu) / c_pu) * (g_coc / (1.0 - g_coc)), 0.0, 0.90)
        sw[is_coc_neg] = 1.0 - w_pos_coc

    neg_sum = float(sw[y == 0].sum())
    n_pos = int((y == 1).sum())
    sw[y == 1] = neg_sum / max(n_pos, 1)
    return sw, float(neg_sum / (2.0 * neg_sum))


def fit_temperature_scaler(probs: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    """Optimize scalar temperature T > 0 on OOF logits via weighted NLL minimization."""
    z = logit(np.clip(probs, PROB_EPS, 1.0 - PROB_EPS))
    res = minimize(
        lambda params: log_loss(y, expit(z / params[0]), sample_weight=sample_weight),
        x0=[1.0],
        bounds=[(0.15, 10.0)],
        method="L-BFGS-B",
    )
    return float(res.x[0])


def fit_platt_calibrator(probs: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> LogisticRegression:
    """Fit 1D Platt logistic calibrator on OOF logits."""
    z = logit(np.clip(probs, PROB_EPS, 1.0 - PROB_EPS)).reshape(-1, 1)
    cal = LogisticRegression(C=1e6, max_iter=1000, random_state=SEED)
    cal.fit(z, y, sample_weight=sample_weight)
    return cal


def apply_prior_shift(probs: np.ndarray, pi_src: float, pi_tgt: float | None) -> np.ndarray:
    """Shift calibrated probabilities from source prevalence pi_src to target pi_tgt in logit space."""
    p_clip = np.clip(probs, PROB_EPS, 1.0 - PROB_EPS)
    if pi_tgt is None:
        return p_clip
    z = logit(p_clip) - logit(pi_src) + logit(pi_tgt)
    return expit(z)


def fit_regime_suite(
    regime: str,
    X: np.ndarray,
    y: np.ndarray,
    cids: np.ndarray,
    is_coc_neg: np.ndarray,
) -> dict:
    """Fit full models, Butina-OOF calibrators, and CalibratedClassifierCV baseline for a regime."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_splits = list(sgkf.split(X, y, cids))
    for fold_idx, (tr_i, va_i) in enumerate(cv_splits):
        if not set(cids[tr_i]).isdisjoint(set(cids[va_i])):
            raise AssertionError(f"Butina cluster leakage in fold {fold_idx}")

    use_pu = "PU_Weighted" in regime
    if use_pu:
        sample_weight, pi_src = compute_elkan_noto_weights(X, y, cv_splits, is_coc_neg)
    else:
        sample_weight = None
        pi_src = float(y.mean())

    base_specs = build_base_estimators(regime)
    oof_probs = {m: np.zeros(len(y), dtype=float) for m in base_specs}

    for tr_i, va_i in cv_splits:
        sc_fold = StandardScaler().fit(X[tr_i])
        sw_tr = sample_weight[tr_i] if sample_weight is not None else None
        for mname, est in base_specs.items():
            clf = clone(est)
            X_tr_in = sc_fold.transform(X[tr_i]) if mname == "LogisticRegression" else X[tr_i]
            X_va_in = sc_fold.transform(X[va_i]) if mname == "LogisticRegression" else X[va_i]
            if sw_tr is not None:
                clf.fit(X_tr_in, y[tr_i], sample_weight=sw_tr)
            else:
                clf.fit(X_tr_in, y[tr_i])
            oof_probs[mname][va_i] = clf.predict_proba(X_va_in)[:, 1]

    scaler_full = StandardScaler().fit(X)
    models_full: dict[str, object] = {}
    for mname, est in base_specs.items():
        clf = clone(est)
        X_in = scaler_full.transform(X) if mname == "LogisticRegression" else X
        if sample_weight is not None:
            clf.fit(X_in, y, sample_weight=sample_weight)
        else:
            clf.fit(X_in, y)
        models_full[mname] = clf

    xgb_cal_cv = None
    if not use_pu:
        xgb_cal_cv = CalibratedClassifierCV(clone(base_specs["XGBoost"]), method="sigmoid", cv=cv_splits)
        xgb_cal_cv.fit(X, y)

    temps = {m: fit_temperature_scaler(oof_probs[m], y, sample_weight) for m in base_specs}
    platts = {m: fit_platt_calibrator(oof_probs[m], y, sample_weight) for m in base_specs}
    isotonic = {
        m: IsotonicRegression(out_of_bounds="clip").fit(oof_probs[m], y, sample_weight=sample_weight)
        for m in base_specs
    }
    oof_sorted = {m: np.sort(oof_probs[m]) for m in base_specs}

    return {
        "regime": regime,
        "pi_src": pi_src,
        "scaler": scaler_full,
        "models": models_full,
        "xgb_cal_cv": xgb_cal_cv,
        "temps": temps,
        "platts": platts,
        "isotonic": isotonic,
        "oof_sorted": oof_sorted,
    }


def predict_all_variants(suite: dict, X_ev: np.ndarray) -> list[tuple[str, str, str, np.ndarray]]:
    """Generate (calibration_method, prior_target, model_name, probs) tuples for an eval matrix."""
    pi_src = suite["pi_src"]
    X_ev_scaled = suite["scaler"].transform(X_ev)
    raw = {
        "LogisticRegression": suite["models"]["LogisticRegression"].predict_proba(X_ev_scaled)[:, 1],
        "RandomForest": suite["models"]["RandomForest"].predict_proba(X_ev)[:, 1],
        "XGBoost": suite["models"]["XGBoost"].predict_proba(X_ev)[:, 1],
    }

    outputs: list[tuple[str, str, str, np.ndarray]] = []

    # 1. Raw uncalibrated + v2 CalibratedClassifierCV baseline
    for mname, p in raw.items():
        outputs.append(("Uncalibrated", f"Native_{pi_src:.1%}", mname, p))
    if suite["xgb_cal_cv"] is not None:
        outputs.append(
            (
                "CalibratedCV_Sigmoid",
                f"Native_{pi_src:.1%}",
                "XGBoost_CalibratedCV",
                suite["xgb_cal_cv"].predict_proba(X_ev)[:, 1],
            )
        )

    # 2. Temperature scaling, Platt OOF, and Isotonic OOF across Native / 50% / 1% priors
    prior_targets: list[tuple[str, float | None]] = [
        (f"Native_{pi_src:.1%}", None),
        ("Prior_50pct", 0.50),
        ("Prior_1pct", 0.01),
    ]

    for cal_name in ("TempScaling", "Platt_OOF", "Isotonic_OOF"):
        cal_base: dict[str, np.ndarray] = {}
        for mname, p_raw in raw.items():
            p_clip = np.clip(p_raw, PROB_EPS, 1.0 - PROB_EPS)
            if cal_name == "TempScaling":
                cal_base[mname] = expit(logit(p_clip) / suite["temps"][mname])
            elif cal_name == "Platt_OOF":
                cal_base[mname] = suite["platts"][mname].predict_proba(logit(p_clip).reshape(-1, 1))[:, 1]
            else:
                cal_base[mname] = np.clip(suite["isotonic"][mname].predict(p_raw), PROB_EPS, 1.0 - PROB_EPS)

        for prior_label, pi_tgt in prior_targets:
            # Avoid duplicating Native_50.0% and Prior_50pct when PU balancing already sets pi_src=0.50
            if pi_tgt is not None and abs(pi_src - pi_tgt) < 1e-4:
                continue
            shifted = {
                mname: apply_prior_shift(p_cal, pi_src, pi_tgt) for mname, p_cal in cal_base.items()
            }
            for mname, p_sh in shifted.items():
                outputs.append((cal_name, prior_label, mname, p_sh))

            ens_soft = (
                shifted["LogisticRegression"] + shifted["RandomForest"] + shifted["XGBoost"]
            ) / 3.0
            outputs.append((cal_name, prior_label, "Consensus_SoftVote", ens_soft))

            if cal_name == "TempScaling":
                mean_logit = (
                    logit(np.clip(shifted["LogisticRegression"], PROB_EPS, 1.0 - PROB_EPS))
                    + logit(np.clip(shifted["RandomForest"], PROB_EPS, 1.0 - PROB_EPS))
                    + logit(np.clip(shifted["XGBoost"], PROB_EPS, 1.0 - PROB_EPS))
                ) / 3.0
                outputs.append((cal_name, prior_label, "Consensus_LogitAvg", expit(mean_logit)))

    # 3. Raw soft voting and rank-averaged consensus ensembles
    ens_raw = (raw["LogisticRegression"] + raw["RandomForest"] + raw["XGBoost"]) / 3.0
    outputs.append(("Uncalibrated", f"Native_{pi_src:.1%}", "Consensus_SoftVote", ens_raw))

    ecdf_ranks = []
    batch_ranks = []
    n_ev = len(X_ev)
    for mname, p_raw in raw.items():
        ref_sorted = suite["oof_sorted"][mname]
        ecdf_ranks.append(np.searchsorted(ref_sorted, p_raw, side="right") / float(len(ref_sorted)))
        batch_ranks.append((rankdata(p_raw, method="average") - 0.5) / float(n_ev))

    p_ecdf = np.mean(ecdf_ranks, axis=0)
    outputs.append(("RankAvg_OOF_ECDF", f"Native_{pi_src:.1%}", "Consensus_RankAvg_ECDF", p_ecdf))
    outputs.append(
        ("RankAvg_OOF_ECDF", "Prior_50pct", "Consensus_RankAvg_ECDF", apply_prior_shift(p_ecdf, pi_src, 0.50))
    )
    outputs.append(
        ("RankAvg_OOF_ECDF", "Prior_1pct", "Consensus_RankAvg_ECDF", apply_prior_shift(p_ecdf, pi_src, 0.01))
    )
    outputs.append(("RankAvg_Batch", "Batch_Uniform", "Consensus_RankAvg_Batch", np.mean(batch_ranks, axis=0)))

    return outputs


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Compute AUROC, PR_AUC, MCC, Brier, ECE, and HardNeg_FPR."""
    pred = (probs >= 0.5).astype(int)
    neg_mask = y_true == 0
    fpr = float((pred[neg_mask] == 1).mean()) if neg_mask.any() else 0.0
    return {
        "AUROC": round(float(roc_auc_score(y_true, probs)), 4),
        "PR_AUC": round(float(average_precision_score(y_true, probs)), 4),
        "MCC": round(float(matthews_corrcoef(y_true, pred)), 4),
        "Brier": round(float(brier_score_loss(y_true, probs)), 4),
        "ECE": round(expected_calibration_error(y_true, probs), 4),
        "HardNeg_FPR": round(fpr, 4),
    }


def main() -> None:
    print("Loading leak-free v2 datasets and computing ECFP4+MACCS+Chelation2D features...")
    aug_train, eval_sets, X_tr, y_tr, cids_tr, is_coc_neg = load_leak_free_datasets()
    X_loco_tr, y_loco_tr, cids_loco_tr, coc_loco_tr, X_loco_te, y_loco_te = (
        build_loco_hydroxamate_split(aug_train, X_tr, y_tr, cids_tr, is_coc_neg)
    )

    regimes = [
        "Standard_v2",
        "PU_Weighted",
        "LOCO_Reg",
        "PU_Weighted_LOCO_Reg",
    ]

    all_rows: list[dict] = []
    for regime in regimes:
        print(f"\nFitting regime: {regime} ...")
        full_suite = fit_regime_suite(regime, X_tr, y_tr, cids_tr, is_coc_neg)
        loco_suite = fit_regime_suite(regime, X_loco_tr, y_loco_tr, cids_loco_tr, coc_loco_tr)
        print(f"  pi_src={full_suite['pi_src']:.4f}, fitted temperatures={ {k: round(v, 3) for k, v in full_suite['temps'].items()} }")

        # Map each (calibration_method, prior_target, model_name) -> LOCO_Hydroxamate_Recall
        # Note: for prior_target matching Native_*, key by ("Native", model) so LOCO pi_src (e.g. 0.106) matches full pi_src (0.236).
        loco_outputs = predict_all_variants(loco_suite, X_loco_te)
        loco_lookup: dict[tuple[str, str, str], tuple[float, dict[str, float]]] = {}
        for cal_m, prior_lbl, mname, p_loco in loco_outputs:
            norm_prior = "Native" if prior_lbl.startswith("Native_") else prior_lbl
            pos_rec = round(float((p_loco[y_loco_te == 1] >= 0.5).mean()), 4)
            loco_metrics = compute_metrics(y_loco_te, p_loco)
            loco_lookup[(cal_m, norm_prior, mname)] = (pos_rec, loco_metrics)

        for ev_name, _, X_ev, y_ev in eval_sets:
            ev_outputs = predict_all_variants(full_suite, X_ev)
            for cal_m, prior_lbl, mname, p_ev in ev_outputs:
                norm_prior = "Native" if prior_lbl.startswith("Native_") else prior_lbl
                loco_rec = loco_lookup[(cal_m, norm_prior, mname)][0]
                m_dict = compute_metrics(y_ev, p_ev)
                all_rows.append(
                    {
                        "training_regime": regime,
                        "calibration_method": cal_m,
                        "prior_target": prior_lbl,
                        "model": mname,
                        "eval_set": ev_name,
                        "n_eval": int(len(y_ev)),
                        "n_pos_eval": int(y_ev.sum()),
                        **m_dict,
                        "LOCO_Hydroxamate_Recall": loco_rec,
                    }
                )

        for (cal_m, norm_prior, mname), (loco_rec, loco_m) in loco_lookup.items():
            prior_lbl = f"Native_{loco_suite['pi_src']:.1%}" if norm_prior == "Native" else norm_prior
            all_rows.append(
                {
                    "training_regime": regime,
                    "calibration_method": cal_m,
                    "prior_target": prior_lbl,
                    "model": mname,
                    "eval_set": "LOCO_Hydroxamate_Strict",
                    "n_eval": int(len(y_loco_te)),
                    "n_pos_eval": int(y_loco_te.sum()),
                    **loco_m,
                    "LOCO_Hydroxamate_Recall": loco_rec,
                }
            )

    out_df = pd.DataFrame(all_rows)
    out_path = RESULTS_DIR / "v2_calibration_and_ensemble_benchmark.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path} ({len(out_df)} rows)")

    # Print concise executive summary of key comparisons
    for ev_name in ["Temporal_2025", "NPBDetect_test_unseen", "External_Blind_PubChem_unseen", "Table_S7"]:
        print(f"\n=== Top methods on {ev_name} (sorted by MCC, then -Brier) ===")
        sub = out_df[out_df["eval_set"] == ev_name].sort_values(
            ["MCC", "PR_AUC", "Brier"], ascending=[False, False, True]
        ).head(10)
        print(
            sub[
                [
                    "training_regime",
                    "calibration_method",
                    "prior_target",
                    "model",
                    "AUROC",
                    "PR_AUC",
                    "MCC",
                    "Brier",
                    "ECE",
                    "HardNeg_FPR",
                    "LOCO_Hydroxamate_Recall",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
