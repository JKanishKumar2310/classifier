"""Score the 48 experimentally CAS-tested COCONUT molecules from Table_S7.xlsx."""

from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from predict import predict_smiles_list

TABLE_S7_PATH = Path("Table_S7.xlsx")
TRAIN_REF_PATH = Path("./models/train_reference.npz")
OUT_PATH = Path("./results/table_s7_predictions.csv")


def main() -> None:
    df = pd.read_excel(TABLE_S7_PATH, header=1)
    df = df[df["SMILES"].notna()].copy()
    df["cas_positive"] = df["Positive in CAS tesd"].astype(str).str.strip().eq("Y")

    # Check overlap against training InChIKey[:14]
    ref = np.load(TRAIN_REF_PATH, allow_pickle=False)
    train_iks = set(ref["inchikey14"].tolist())

    lfc = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(50)
    te.SetMaxTransforms(50)

    iks = []
    for smi in df["SMILES"].astype(str):
        mol = Chem.MolFromSmiles(smi.strip())
        if mol is None:
            iks.append("")
            continue
        mol = rdMolStandardize.MetalDisconnector().Disconnect(mol)
        mol = lfc.choose(mol)
        mol = uncharger.uncharge(mol)
        mol = te.Canonicalize(mol)
        iks.append(Chem.MolToInchiKey(mol)[:14])

    preds = predict_smiles_list(df["SMILES"].astype(str).tolist(), model_name="XGBoost")
    out = pd.concat(
        [
            df[
                [
                    "Compound ID",
                    "COCONUT ID",
                    "Name",
                    "Ligand",
                    "Producer type",
                    "cas_positive",
                    "Max tanimoto similarity with known siderophores",
                ]
            ].reset_index(drop=True),
            pd.Series(iks, name="inchikey14"),
            pd.Series([ik in train_iks for ik in iks], name="in_training_set"),
            preds.drop(columns=["input_smiles"]).reset_index(drop=True),
        ],
        axis=1,
    )
    out.to_csv(OUT_PATH, index=False)

    unseen = out[~out["in_training_set"]]
    print(f"Table S7 total: {len(out)} | Unseen (not in training set): {len(unseen)}")
    print("CAS positive vs Model prediction (all 48):")
    print(pd.crosstab(out["cas_positive"], out["prediction"]))
    print("\nSummary on CAS-positive (n=40):")
    cas_pos = out[out["cas_positive"]]
    print("  prob >= 0.5:", int((cas_pos["prob_siderophore"] >= 0.5).sum()), "/", len(cas_pos))
    print("  SIDEROPHORE_LIKE (in-domain):", int((cas_pos["prediction"] == "SIDEROPHORE_LIKE").sum()), "/", len(cas_pos))
    print("  OOD abstained:", int((cas_pos["prediction"] == "OUT_OF_DOMAIN / ABSTAIN").sum()), "/", len(cas_pos))
    print("\nSummary on CAS-negative (n=8):")
    cas_neg = out[~out["cas_positive"]]
    print("  prob >= 0.5:", int((cas_neg["prob_siderophore"] >= 0.5).sum()), "/", len(cas_neg))
    print(out[["Compound ID", "Name", "cas_positive", "prob_siderophore", "max_tanimoto", "prediction", "detected_motifs", "in_training_set"]].to_string(index=False))


if __name__ == "__main__":
    main()
