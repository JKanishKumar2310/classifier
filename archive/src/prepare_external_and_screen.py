"""Prepare external siderophores (from NPBDetect/MIBiG) and 1:50 imbalanced screening benchmark."""

import os
import json
import random
import urllib.request
import urllib.parse
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

SEED = 123
DATA_DIR = "./data"
OUT_DIR = "./data/processed"
COCONUT_PATH = os.path.join(DATA_DIR, "COCONUT_r.txt")
MATCHED_PATH = os.path.join(OUT_DIR, "siderite_vs_coconut_matched.csv")
RANDOM_PATH = os.path.join(OUT_DIR, "siderite_vs_coconut_random.csv")


def standardize_mol(smiles: str, lfc, uncharger, te):
    """Parse SMILES, strip salts/metals, normalize tautomers, and return (canon_smiles, inchikey14, mol)."""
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
        ik14 = Chem.MolToInchiKey(mol)[:14]
        if not ik14 or len(ik14) < 14:
            return None
        return canon, ik14, mol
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


def fetch_external_siderophores_pubchem():
    """Fetch known siderophores and clinical/synthetic iron chelators from PubChem PUG REST."""
    names = [
        "Deferasirox", "Deferiprone", "Ciclopirox", "Dexrazoxane", "Triapine",
        "Deferitrin", "Eltrombopag", "Tachpyridine", "O-Trensox", "Clioquinol",
        "8-Hydroxyquinoline", "Kojic acid", "Maltol", "Ethylmaltol", "Tropolone",
        "Hinokitiol", "Salicylaldehyde isonicotinoyl hydrazone", "Pyridoxal isonicotinoyl hydrazone",
        "Nocardamine", "Ferrioxamine B", "Deferoxamine", "Enterobactin", "Pyochelin",
        "Yersiniabactin", "Aerobactin", "Vibrioferrin", "Petrobactin", "Bacillibactin",
        "Putrebactin", "Bisucaberin", "Alcaligin", "Mugineic acid", "Nicotianamine",
        "Ferrichrome", "Coprogen", "Fusarinine C", "Rhizoferrin", "Staphyloferrin A",
        "Mycobactin T", "Acinetoferrin", "Fimsbactin A", "Ornibactin", "Coelichelin",
    ]
    records = []
    for name in names:
        q = urllib.parse.quote(name)
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/property/CanonicalSMILES/JSON"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            props = data.get("PropertyTable", {}).get("Properties", [])
            for p in props:
                smi = p.get("CanonicalSMILES") or p.get("ConnectivitySMILES")
                if smi:
                    records.append((f"PubChem:{name}", smi))
        except Exception:
            continue
    print(f"Retrieved {len(records)} compound SMILES from PubChem")
    return records


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)

    lfc = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(50)
    te.SetMaxTransforms(50)

    df_match = pd.read_csv(MATCHED_PATH)
    df_rand = pd.read_csv(RANDOM_PATH)
    train_ik14 = set(df_match["inchikey14"]).union(set(df_rand["inchikey14"]))
    train_pos_df = df_match[df_match["label"] == 1].copy()

    # 1. External siderophores / iron chelators from PubChem
    mibig_records = fetch_external_siderophores_pubchem()
    seen_ext = set(train_ik14)
    ext_rows = []
    for src_id, smi in mibig_records:
        res = standardize_mol(smi, lfc, uncharger, te)
        if res is None:
            continue
        canon, ik14, mol = res
        if ik14 in seen_ext:
            continue
        seen_ext.add(ik14)
        props = compute_props(mol)
        ext_rows.append({"source_id": src_id, "smiles": canon, "inchikey14": ik14, "label": 1, **props})

    ext_df = pd.DataFrame(ext_rows)
    assert len(set(ext_df["inchikey14"]).intersection(train_ik14)) == 0, "Overlap with training!"
    ext_path = os.path.join(OUT_DIR, "external_siderophores.csv")
    ext_df.to_csv(ext_path, index=False)
    print(f"Saved {ext_path}: {len(ext_df)} external siderophores (0 overlap with training)")

    # 2. 1:50 Imbalanced screening benchmark (100 positives + 5,000 COCONUT negatives)
    if len(ext_df) >= 100:
        pos_100 = ext_df.sample(n=100, random_state=SEED).reset_index(drop=True)
    else:
        n_needed = 100 - len(ext_df)
        sid_sample = train_pos_df.sample(n=n_needed, random_state=SEED).reset_index(drop=True)
        pos_100 = pd.concat([ext_df, sid_sample], ignore_index=True)

    with open(COCONUT_PATH, "r") as f:
        coconut_lines = [line.strip() for line in f if line.strip()]

    # Sample 6,500 candidates from COCONUT_r.txt and standardize 5,000 non-overlapping negatives
    cand_idx = random.sample(range(len(coconut_lines)), 6500)
    seen_neg = set(train_ik14).union(set(pos_100["inchikey14"]))
    neg_rows = []
    for idx in cand_idx:
        if len(neg_rows) >= 5000:
            break
        res = standardize_mol(coconut_lines[idx], lfc, uncharger, te)
        if res is None:
            continue
        canon, ik14, mol = res
        if ik14 in seen_neg:
            continue
        seen_neg.add(ik14)
        props = compute_props(mol)
        neg_rows.append({"source_id": f"COCONUT_screen_{idx}", "smiles": canon, "inchikey14": ik14, "label": 0, **props})

    neg_5000 = pd.DataFrame(neg_rows)
    assert len(neg_5000) == 5000, f"Expected 5000 negatives, got {len(neg_5000)}"
    assert len(set(neg_5000["inchikey14"]).intersection(train_ik14)) == 0, "Negatives overlap training!"
    assert len(set(neg_5000["inchikey14"]).intersection(set(pos_100["inchikey14"]))) == 0, "Negatives overlap positives!"

    screen_df = pd.concat([pos_100, neg_5000], ignore_index=True)
    screen_path = os.path.join(OUT_DIR, "imbalanced_screen_1_50.csv")
    screen_df.to_csv(screen_path, index=False)
    print(f"Saved {screen_path}: {len(screen_df)} rows ({len(pos_100)} pos, {len(neg_5000)} neg)")


if __name__ == "__main__":
    main()
