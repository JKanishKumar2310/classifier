"""Curate biologically grounded microbial hard negatives & unseen siderophores from NPBDetect + MIBiG 4.0."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

PROJECT_DIR = Path(__file__).resolve().parent.parent
MIBIG_DIR = PROJECT_DIR / "data" / "mibig" / "mibig_json_4.0"
NPB_TRAIN = PROJECT_DIR / "data" / "mibig" / "npbdetect_train_labels.csv"
NPB_TEST = PROJECT_DIR / "data" / "mibig" / "npbdetect_test_labels.csv"
TRAIN_REF = PROJECT_DIR / "models" / "train_reference.npz"
OUT_PATH = PROJECT_DIR / "data" / "processed" / "mibig_hard_benchmark.csv"

ACT_COLS = [
    "antibacterial",
    "antifungal",
    "cytotoxic_antitumor",
    "inhibitor",
    "surfactant",
    "antiprotozoal",
    "antiviral",
    "siderophore",
]


def standardize_mol(smiles: str, lfc, uncharger, te):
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
        return canon, ik14
    except Exception:
        return None


def main() -> None:
    lfc = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(50)
    te.SetMaxTransforms(50)

    ref = np.load(TRAIN_REF, allow_pickle=False)
    train_iks = set(ref["inchikey14"].tolist())

    tr = pd.read_csv(NPB_TRAIN)
    tr["npb_split"] = "NPBDetect_train"
    te_df = pd.read_csv(NPB_TEST)
    te_df["npb_split"] = "NPBDetect_test"
    npb = pd.concat([tr, te_df], ignore_index=True)

    raw_rows = []
    for _, row in npb.iterrows():
        bgc_id = str(row["ID"]).strip()
        json_path = MIBIG_DIR / f"{bgc_id}.json"
        if not json_path.exists():
            continue
        with open(json_path) as f:
            data = json.load(f)
        acts = [c for c in ACT_COLS if int(row[c]) == 1]
        is_sid = int(row["siderophore"]) == 1
        for comp in data.get("compounds", []):
            smi = comp.get("structure")
            if not smi:
                continue
            res = standardize_mol(smi, lfc, uncharger, te)
            if res is None:
                continue
            canon, ik14 = res
            raw_rows.append(
                {
                    "bgc_id": bgc_id,
                    "npb_split": row["npb_split"],
                    "compound_name": comp.get("name", ""),
                    "activities": ";".join(acts),
                    "label": 1 if is_sid else 0,
                    "smiles": canon,
                    "inchikey14": ik14,
                    "in_siderite_train": ik14 in train_iks,
                }
            )

    df = pd.DataFrame(raw_rows)
    # Deduplicate by InChIKey[:14]; if any InChIKey[:14] has conflicting labels, label=1 takes precedence
    df = df.sort_values("label", ascending=False).drop_duplicates(subset=["inchikey14"]).reset_index(drop=True)
    df.to_csv(OUT_PATH, index=False)

    unseen = df[~df["in_siderite_train"]]
    print(f"Saved {OUT_PATH}: {len(df)} unique MIBiG compounds")
    print(f"  Total label=1 (siderophore): {int((df['label']==1).sum())}, label=0 (microbial non-siderophore): {int((df['label']==0).sum())}")
    print(f"  Strictly unseen (not in training set): {len(unseen)} (unseen pos={int((unseen['label']==1).sum())}, unseen neg={int((unseen['label']==0).sum())})")


if __name__ == "__main__":
    main()
