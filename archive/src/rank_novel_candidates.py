"""Rank COCONUT screen hits as novel siderophore leads.

Novelty is measured against the *current* production training reference
(models/train_reference.npz), not the precomputed column, because the screen
predates the 2025 retrain.  A candidate is treated as a plausible new
siderophore if it:

  * is absent from SIDERITE 2025 by InChIKey[:14],
  * lies in the target chemical space (nearest known siderophore Tc <= 0.60),
  * carries at least 6 distinct Fe(III)-binding atoms, the number needed for a
    1:1 octahedral complex (~three bidentate groups),
  * is predicted siderophore-like by both XGBoost and LogisticRegression.

Donor atoms are counted per atom, not per SMARTS match. Overlapping groups
(a catechol that also matches two phenolates, an alpha-hydroxy acid that also
matches a carboxylate) are counted once. Earlier versions summed the matches
and overestimated denticity.
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from predict import chelating_donor_atoms

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def donor_profile(mol: Chem.Mol) -> tuple[int, dict]:
    """Unique Fe(III)-binding atom count (see predict.chelating_donor_atoms)."""
    return chelating_donor_atoms(mol)


def pubchem_title(inchikey: str) -> tuple[object, str]:
    if not isinstance(inchikey, str) or not inchikey:
        return None, ""
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/"
        f"{urllib.parse.quote(inchikey)}/property/Title/JSON"
    )
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            p = json.loads(r.read().decode())["PropertyTable"]["Properties"][0]
        return p.get("CID"), p.get("Title", "")
    except Exception:
        return None, ""


def main() -> None:
    ref = np.load(ROOT / "models/train_reference.npz", allow_pickle=True)
    ref_ecfp = ref["ecfp4"].astype(np.float32)
    ref_keys = ref["inchikey14"]

    train = pd.read_csv(ROOT / "data/processed/siderite_2025_full_matched.csv")
    key_to_name = (
        train[train["label"] == 1]
        .drop_duplicates("inchikey14")
        .set_index("inchikey14")["Siderophore name"]
        .to_dict()
    )

    # Known SIDERITE 2025 structures (the model saw 991 of these in training)
    from rdkit.Chem.MolStandardize import rdMolStandardize

    md, lf, un = (
        rdMolStandardize.MetalDisconnector(),
        rdMolStandardize.LargestFragmentChooser(),
        rdMolStandardize.Uncharger(),
    )

    def siderite_key(s):
        if not isinstance(s, str):
            return ""
        m = Chem.MolFromSmiles(s)
        if m is None:
            return ""
        try:
            return Chem.MolToInchiKey(un.uncharge(lf.choose(md.Disconnect(m))))[:14]
        except Exception:
            return ""

    siderite = pd.read_excel(ROOT / "data/siderite_2025/SIDERITE_unique_structures_20251231.xlsx")
    siderite_keys = {siderite_key(s) for s in siderite["Canonical SMILES"]} - {""}

    df = pd.read_csv(OUT / "coconut_tier1_triaged.csv")
    cand = df[
        (df["detected_motifs"].fillna("") != "")
        & (df["xgb_prob"] >= 0.80)
        & (df["lr_prob"] >= 0.80)
        & (~df["inchikey"].str[:14].isin(siderite_keys))
    ].copy()

    nearest_tc, nearest_name, donors = [], [], []
    for smi in cand["smiles"]:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            nearest_tc.append(np.nan), nearest_name.append(""), donors.append((0, {}))
            continue
        fp = GEN.GetFingerprintAsNumPy(m).astype(np.float32)
        inter = ref_ecfp @ fp
        union = ref_ecfp.sum(1) + fp.sum() - inter
        tc = inter / np.maximum(union, 1)
        j = int(np.argmax(tc))
        nearest_tc.append(float(tc[j]))
        nearest_name.append(key_to_name.get(ref_keys[j], str(ref_keys[j])))
        donors.append(donor_profile(m))

    cand["nearest_siderophore_tc"] = np.round(nearest_tc, 4)
    cand["nearest_siderophore"] = nearest_name
    cand["donor_atoms"] = [d[0] for d in donors]
    cand["donor_detail"] = [str(d[1]) for d in donors]

    # Novel-lead filters
    leads = cand[
        (cand["nearest_siderophore_tc"] >= 0.30)
        & (cand["nearest_siderophore_tc"] <= 0.60)
        & (cand["donor_atoms"] >= 6)
    ].copy()
    leads = leads.sort_values(
        ["donor_atoms", "xgb_prob"], ascending=[False, False]
    ).reset_index(drop=True)

    titles = [pubchem_title(k) for k in leads["inchikey"].head(40)]
    leads["pubchem_cid"] = [t[0] for t in titles] + [None] * (len(leads) - len(titles))
    leads["pubchem_title"] = [t[1] for t in titles] + [""] * (len(leads) - len(titles))

    cols = [
        "compound_name", "smiles", "xgb_prob", "lr_prob",
        "nearest_siderophore_tc", "nearest_siderophore", "donor_atoms",
        "donor_detail", "detected_motifs", "organism_group", "organism_taxonomy",
        "lotus_id", "inchikey", "pubchem_cid", "pubchem_title",
    ]
    leads[cols].to_csv(OUT / "novel_siderophore_shortlist.csv", index=False)
    cand[[c for c in cols if c in cand.columns]].to_csv(
        OUT / "coconut_candidates_novelty_annotated.csv", index=False
    )

    print(f"{len(cand)} ensemble-strong, non-SIDERITE candidates")
    print(f"{len(leads)} pass novelty + hexadentate-donor filters")
    print(leads["organism_group"].value_counts(dropna=False).to_string())
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(
        leads[["compound_name", "xgb_prob", "nearest_siderophore_tc",
               "nearest_siderophore", "donor_atoms", "organism_group",
               "pubchem_title"]].head(25).to_string(index=False)
    )


if __name__ == "__main__":
    main()
