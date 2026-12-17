"""Mine NPAtlas and unannotated MIBiG 4.0 compounds for novel siderophore discovery."""

import json
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "src"))
from predict import standardize_mol  # noqa: E402

DATA_DIR = PROJECT_DIR / "data"
OUT_PATH = DATA_DIR / "processed/discovery_pool_npatlas_mibig.csv"


def _std_worker(item):
    """Standardize a single (idx, smiles) tuple in a worker process."""
    idx, smi = item
    mol, canon = standardize_mol(smi)
    if mol is None or not canon:
        return idx, None, None
    try:
        ik14 = Chem.MolToInchiKey(mol)[:14]
        if not ik14 or len(ik14) < 14:
            return idx, None, None
        return idx, canon, ik14
    except Exception:
        return idx, None, None


def parallel_standardize(smiles_list: list[str]) -> list[tuple[str | None, str | None]]:
    """Standardize a list of SMILES using multiprocessing."""
    n_workers = min(8, cpu_count())
    items = list(enumerate(smiles_list))
    results = [None] * len(smiles_list)
    with Pool(processes=n_workers) as pool:
        for idx, canon, ik14 in pool.imap_unordered(_std_worker, items, chunksize=500):
            results[idx] = (canon, ik14)
    return results


def build_exclusion_set() -> set[str]:
    """Build exclusion set of all known siderophore InChIKey[:14]."""
    excl = set()

    # 1. SIDERITE 2023
    df23 = pd.read_csv(DATA_DIR / "Sid_tmap20230306.csv", sep="\t")
    res23 = parallel_standardize(df23["Canonical SMILES"].astype(str).tolist())
    for _, ik14 in res23:
        if ik14:
            excl.add(ik14)

    # 2. SIDERITE 2025
    df25 = pd.read_excel(DATA_DIR / "siderite_2025/SIDERITE_unique_structures_20251231.xlsx")
    res25 = parallel_standardize(df25["Canonical SMILES"].astype(str).tolist())
    for _, ik14 in res25:
        if ik14:
            excl.add(ik14)

    # 3. mibig_hard_benchmark.csv (label == 1)
    mibig_hard_path = DATA_DIR / "processed/mibig_hard_benchmark.csv"
    if mibig_hard_path.exists():
        df_mh = pd.read_csv(mibig_hard_path)
        for ik in df_mh[df_mh["label"] == 1]["inchikey14"].dropna():
            excl.add(str(ik))

    return excl


def main() -> None:
    print("Building known siderophore exclusion set...")
    excl_ik14 = build_exclusion_set()
    print(f"Initial exclusion set size: {len(excl_ik14)} InChIKey[:14]")

    # 1. Parse MIBiG 4.0 JSONs
    mibig_dir = DATA_DIR / "mibig/mibig_json_4.0"
    mibig_raw = []
    mibig_sid_smiles = []
    for p in sorted(mibig_dir.glob("*.json")):
        with open(p) as f:
            d = json.load(f)
        bgc_id = d.get("accession", p.stem)
        org = d.get("taxonomy", {}).get("name", "")
        for comp in d.get("compounds", []):
            smi = comp.get("structure")
            if not smi:
                continue
            bio = comp.get("bioactivities", [])
            bio_str = json.dumps(bio)
            if "siderophore" in bio_str.lower():
                mibig_sid_smiles.append(smi)
                continue
            mibig_raw.append(
                {
                    "source_db": "MIBiG4",
                    "source_id": bgc_id,
                    "compound_name": comp.get("name", ""),
                    "origin_type": "Microbial_BGC",
                    "organism": org,
                    "doi": "",
                    "bioactivities": bio_str,
                    "raw_smiles": smi,
                }
            )

    if mibig_sid_smiles:
        for _, ik14 in parallel_standardize(mibig_sid_smiles):
            if ik14:
                excl_ik14.add(ik14)
    print(f"Exclusion set after MIBiG 4.0 siderophore bioactivities: {len(excl_ik14)}")

    # Standardize MIBiG 4.0 non-siderophore compounds
    mibig_std = parallel_standardize([r["raw_smiles"] for r in mibig_raw])
    seen_mibig = set()
    mibig_clean = []
    for row, (canon, ik14) in zip(mibig_raw, mibig_std):
        if not canon or not ik14 or ik14 in excl_ik14 or ik14 in seen_mibig:
            continue
        seen_mibig.add(ik14)
        row["smiles"] = canon
        row["inchikey14"] = ik14
        del row["raw_smiles"]
        mibig_clean.append(row)
    print(f"MIBiG 4.0: {len(mibig_raw)} raw -> {len(mibig_clean)} unique non-siderophore")

    # 2. Parse NPAtlas
    npa_df = pd.read_csv(DATA_DIR / "npatlas/NPAtlas_download.tsv", sep="\t", low_memory=False)
    npa_smiles = npa_df["compound_smiles"].astype(str).tolist()
    npa_std = parallel_standardize(npa_smiles)
    seen_npa = set()
    npa_clean = []
    for (_, row), (canon, ik14) in zip(npa_df.iterrows(), npa_std):
        if not canon or not ik14 or ik14 in excl_ik14 or ik14 in seen_npa:
            continue
        seen_npa.add(ik14)
        genus = str(row.get("genus", "") or "")
        species = str(row.get("origin_species", "") or "")
        org = f"{genus} {species}".strip()
        npa_clean.append(
            {
                "source_db": "NPAtlas",
                "source_id": str(row.get("npaid", "")),
                "compound_name": str(row.get("compound_name", "")),
                "origin_type": str(row.get("origin_type", "")),
                "organism": org,
                "doi": str(row.get("origin_reference_doi", "") or ""),
                "bioactivities": "",
                "smiles": canon,
                "inchikey14": ik14,
            }
        )
    print(f"NPAtlas: {len(npa_df)} raw -> {len(npa_clean)} unique non-siderophore")

    out_df = pd.DataFrame(mibig_clean + npa_clean)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_PATH, index=False)
    print(f"Saved {OUT_PATH}: {len(out_df)} total rows ({len(mibig_clean)} MIBiG4, {len(npa_clean)} NPAtlas)")


if __name__ == "__main__":
    main()
