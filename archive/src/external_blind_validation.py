"""Blind external validation on structures pulled live from PubChem.

This is deliberately independent of the SIDERITE/COCONUT-derived artifacts:
compounds are retrieved by name from PubChem, then any structure that overlaps
the production training reference (same InChIKey[:14]) is flagged so metrics can
be reported on the truly unseen subset as well as the full set.

Positive class  : named siderophores / siderophore-antibiotic conjugates.
Negative class  :
  * non-siderophore natural products / drugs (clear negatives)
  * synthetic or non-microbial iron chelators (scope-stress negatives)
"""

import json
import time
from pathlib import Path

import json as _json
import urllib.parse
import urllib.request

import joblib
import numpy as np
import pandas as pd
from rdkit import RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

from predict import detect_chelating_motifs, max_tanimoto_batch, standardize_mol

RDLogger.DisableLog("rdApp.*")

ROOT = Path(".")
OUT = ROOT / "results"
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
PUG = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{}/property/SMILES,MolecularFormula/JSON"

# --- Curated name lists -----------------------------------------------------
POSITIVES = [
    # catecholate / enterobactin family
    "enterobactin", "bacillibactin", "vibriobactin", "salmochelin S4",
    "trivanchrobactin", "vanchrobactin", "anguibactin", "piscibactin",
    "acinetobactin", "preacinetobactin", "fimsbactin A", "amphi-enterobactin",
    # hydroxamate families
    "ferrichrome", "ferrichrome A", "ferricrocin", "ferrirubin", "ferrirhodin",
    "ferrichrysin", "coprogen", "rhodotorulic acid", "deferoxamine",
    "deferoxamine E", "desferrioxamine B", "fusarinine C",
    "triacetylfusarinine C", "arthrobactin", "schizokinen", "azotochelin",
    "putrebactin", "bisucaberin", "avaroferrin", "nannochelin A",
    "foroxymithine", "mycobactin", "carboxymycobactin", "exochelin",
    # phenol-oxazoline / thiazoline
    "pyochelin", "pyoverdine", "azotobactin", "ornibactin", "pseudomonine",
    "thioquinolobactin", "photobactin", "serratiochelin", "yersiniabactin",
    # carboxylate / citrate-hydroxamate / mixed
    "rhizoferrin", "staphyloferrin A", "staphyloferrin B", "aerobactin",
    "mugineic acid", "nicotianamine", "qinichelin", "oryzachelin",
    "cupriachelin", "taiwachelin", "vicibactin", "rhizobactin 1021",
    "fuscachelin", "heterobactin", "coelichelin", "mirubactin",
    "amphibactin B", "parabactin", "terragine A", "proferrorosamine A",
    "petrobactin", "vulnibactin", "pulicatin A", "madurastatin A1",
    "nocardimicin B", "frankobactin A1", "tenacibactin M", "siderochelin A",
    # siderophore-antibiotic conjugates
    "cefiderocol", "albomycin", "ferrimycin A1", "salmycin A",
]

NEG_NATURAL = [
    "penicillin G", "tetracycline", "vancomycin", "erythromycin", "rifampicin",
    "reserpine", "quinine", "morphine", "caffeine", "paclitaxel",
    "artemisinin", "cholesterol", "glucose", "sucrose", "capsaicin",
    "colchicine", "digoxin", "strychnine", "nicotine", "atropine",
    "chloramphenicol", "streptomycin", "kanamycin", "nystatin",
    "amphotericin B", "lovastatin", "cyclosporin A", "rapamycin",
    "camptothecin", "vincristine", "vinblastine", "etoposide", "berberine",
    "warfarin", "ibuprofen", "aspirin", "paracetamol", "atorvastatin",
    "sildenafil", "midazolam",
]

NEG_CHELATOR = [
    "EDTA", "citric acid", "oxalic acid", "8-hydroxyquinoline", "deferiprone",
    "deferasirox", "penicillamine", "dimercaprol", "phytic acid",
    "acetohydroxamic acid", "salicylic acid", "nitrilotriacetic acid",
    "diethylenetriaminepentaacetic acid", "triethylenetetramine",
]


def fetch(name: str) -> dict | None:
    """Fetch SMILES for a compound name from PubChem (None if unresolved)."""
    try:
        with urllib.request.urlopen(PUG.format(urllib.parse.quote(name)), timeout=20) as r:
            data = _json.loads(r.read().decode())["PropertyTable"]["Properties"][0]
        smi = data.get("SMILES") or data.get("ConnectivitySMILES") or ""
        if not smi:
            return None
        if not smi:
            return None
        return {
            "pubchem_cid": data.get("CID"),
            "pubchem_name": name,
            "smiles": smi,
            "formula": data.get("MolecularFormula", ""),
        }
    except Exception:
        return None


def main() -> None:
    bundle = joblib.load(ROOT / "models/siderophore_models.joblib")
    ref = np.load(ROOT / "models/train_reference.npz")
    ref_ecfp = ref["ecfp4"]

    rows = []
    for group, names in (
        ("siderophore", POSITIVES),
        ("non_siderophore_natural", NEG_NATURAL),
        ("non_siderophore_chelator", NEG_CHELATOR),
    ):
        for name in names:
            rec = fetch(name)
            if rec is None:
                rows.append({"group": group, "pubchem_name": name, "smiles": "", "fetch_status": "unresolved"})
                continue
            rec.update({"group": group, "fetch_status": "ok"})
            rows.append(rec)
            time.sleep(0.15)
    df = pd.DataFrame(rows)
    print(f"fetched {len(df)} names, resolved {(df.get('fetch_status')=='ok').sum()}")

    # --- featurize + predict ------------------------------------------------
    feats, tcs, probs = [], [], {}
    valid = []
    for i, smi in enumerate(df["smiles"].fillna("").tolist()):
        mol, can = standardize_mol(smi)
        if mol is None:
            valid.append(False)
            continue
        valid.append(True)
        fp = MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
        maccs = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8)
        feats.append((fp, maccs))
        df.at[i, "standardized_smiles"] = can
        df.at[i, "inchikey"] = ""
        df.at[i, "detected_motifs"] = ";".join(detect_chelating_motifs(mol))

    df["parsed"] = valid
    df = df[df["parsed"]].reset_index(drop=True)
    ecfp = np.vstack([f[0] for f in feats])
    maccs = np.vstack([f[1] for f in feats])
    X = np.hstack([ecfp, maccs]).astype(np.float32)
    tcs = max_tanimoto_batch(ecfp, ref_ecfp)

    for mname in ("XGBoost", "LogisticRegression", "RandomForest"):
        Xi = bundle["scaler"].transform(X) if mname == "LogisticRegression" else X
        probs[mname] = bundle["models"][mname].predict_proba(Xi)[:, 1]

    df["max_tanimoto"] = np.round(tcs, 4)
    for mname, p in probs.items():
        df[f"prob_{mname}"] = np.round(p, 4)
    df["pred_prob"] = df["prob_XGBoost"]
    df["in_domain"] = df["max_tanimoto"] >= 0.35
    df["pred_positive_at_0.5"] = df["pred_prob"] >= 0.5
    df["pred_label"] = np.where(
        df["pred_prob"] >= 0.65, "SIDEROPHORE_LIKE",
        np.where(df["pred_prob"] < 0.35, "NON_SIDEROPHORE", "UNCERTAIN"),
    )
    df["score_label"] = np.where(~df["in_domain"], "OUT_OF_DOMAIN", df["pred_label"])
    # InChIKey-based training overlap
    from rdkit import Chem
    keys = []
    for smi in df["standardized_smiles"]:
        m = Chem.MolFromSmiles(smi)
        keys.append(Chem.MolToInchiKey(m)[:14] if m else "")
    df["inchikey14"] = keys
    train_keys = set(ref["inchikey14"].tolist()) if "inchikey14" in ref.files else set()

    df.to_csv(OUT / "external_blind_pubchem.csv", index=False)

    # --- metrics ------------------------------------------------------------
    df["y"] = (df["group"] == "siderophore").astype(int)
    metrics = {}

    def block(sub: pd.DataFrame) -> dict:
        if sub["y"].nunique() < 2:
            return {}
        p = sub["pred_prob"].to_numpy()
        y = sub["y"].to_numpy()
        tn, fp, fn, tp = confusion_matrix(y, p >= 0.5).ravel()
        return {
            "n": int(len(sub)),
            "n_pos": int(y.sum()),
            "AUROC": round(float(roc_auc_score(y, p)), 4),
            "PR_AUC": round(float(average_precision_score(y, p)), 4),
            "MCC": round(float(matthews_corrcoef(y, p >= 0.5)), 4),
            "F1": round(float(f1_score(y, p >= 0.5)), 4),
            "Brier": round(float(brier_score_loss(y, p)), 4),
            "accuracy_at_0.5": round(float(accuracy_score(y, p >= 0.5)), 4),
            "sensitivity_at_0.5": round(float(tp / (tp + fn)), 4),
            "specificity_at_0.5": round(float(tn / (tn + fp)), 4),
            "prevalence": round(float(y.mean()), 3),
        }

    df["seen_in_training"] = df["inchikey14"].isin(train_keys) if train_keys else False
    df.to_csv(OUT / "external_blind_pubchem.csv", index=False)

    metrics["all_compounds"] = block(df)
    metrics["in_domain_only"] = block(df[df["in_domain"]])
    metrics["unseen_only"] = block(df[~df["seen_in_training"]])
    for g in sorted(df["group"].unique()):
        sub = df[df["group"] == g]
        metrics[f"group::{g}"] = {
            "n": int(len(sub)),
            "mean_prob": round(float(sub["pred_prob"].mean()), 4),
            "median_prob": round(float(sub["pred_prob"].median()), 4),
            "n_in_domain": int(sub["in_domain"].sum()),
            "n_pred_positive_at_0.5": int(sub["pred_positive_at_0.5"].sum()),
            "n_oot_at_0.35": int((sub["max_tanimoto"] < 0.35).sum()),
        }
    metrics["overlap_with_training_by_inchikey14"] = int(df["inchikey14"].isin(train_keys).sum()) if train_keys else "reference_keys_unavailable"

    # accuracy excluding OOD abstentions
    try:
        in_dom = df[df["in_domain"]]
        metrics["accuracy_in_domain_only"] = round(
            float(accuracy_score(in_dom["y"], in_dom["pred_prob"] >= 0.5)), 4
        )
    except Exception:
        pass

    (OUT / "external_blind_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    # compact readable summary
    print("\n--- failures (siderophores missed / negatives called positive) ---")
    fp = df[(df["y"] == 0) & (df["pred_prob"] >= 0.5)]
    fn = df[(df["y"] == 1) & (df["pred_prob"] < 0.5)]
    print("false positives:", len(fp))
    print(fp[["pubchem_name", "group", "pred_prob", "max_tanimoto", "detected_motifs"]].to_string(index=False))
    print("false negatives:", len(fn))
    print(fn[["pubchem_name", "pred_prob", "max_tanimoto", "detected_motifs"]].to_string(index=False))


if __name__ == "__main__":
    main()
