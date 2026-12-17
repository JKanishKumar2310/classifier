#!/usr/bin/env python3
"""
Triage Tier-1 Consensus COCONUT candidates (xgb_prob >= 0.80, lr_prob >= 0.80,
max_tanimoto >= 0.35), mark novelty sweet spot (0.35 <= max_tanimoto <= 0.60),
and annotate compound name + organism taxonomy via LOTUS API (polite max_workers=6).
"""

import concurrent.futures
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

PROJECT_DIR = Path(".")
INPUT_CSV = PROJECT_DIR / "results" / "coconut_top_candidates.csv"
OUTPUT_CSV = PROJECT_DIR / "results" / "coconut_tier1_triaged.csv"


def classify_organism_group(tax_str: str) -> str:
    if not tax_str:
        return "Unknown"
    t = tax_str.lower()
    if any(k in t for k in (
        "bacteria", "proteobacteria", "pseudomonadota", "actinomycet", "actinobacteria",
        "firmicutes", "bacillota", "streptomyces", "pseudomonas", "bacillus", "archaea",
        "cyanobacter", "myxococc", "bacteroid", "burkholderia", "mycobacterium", "vibrio",
    )):
        return "Microbial"
    if any(k in t for k in (
        "fungi", "ascomycota", "basidiomycota", "mucoromycota", "penicillium",
        "aspergillus", "fusarium", "tilletia", "ustilago", "trichoderma", "candida",
    )):
        return "Fungi"
    if any(k in t for k in (
        "streptophyta", "viridiplantae", "magnoliopsida", "plantae", "tracheophyta",
        "angiosperm", "fabaceae", "asteraceae", "poaceae", "rosaceae",
    )):
        return "Plant"
    if any(k in t for k in (
        "metazoa", "animalia", "porifera", "cnidaria", "chordata", "mollusca", "arthropoda",
    )):
        return "Animal/Marine"
    return "Unknown"


def _extract_lotus_taxonomy(hit: dict) -> str:
    tax_items = []
    all_taxa = hit.get("allTaxa")
    if isinstance(all_taxa, list):
        tax_items.extend(str(x) for x in all_taxa if x)
    tax_refs = hit.get("taxonomyReferenceObjects")
    if isinstance(tax_refs, dict):
        for ref_sources in tax_refs.values():
            if isinstance(ref_sources, dict):
                for entries in ref_sources.values():
                    if isinstance(entries, list):
                        for org in entries[:3]:
                            if isinstance(org, dict):
                                for key in ("kingdom", "phylum", "genus", "species", "organism_value"):
                                    if org.get(key):
                                        tax_items.append(str(org[key]))
    return "; ".join(dict.fromkeys(tax_items))


def query_lotus(inchikey: str) -> dict:
    if not inchikey:
        return {"compound_name": "", "lotus_id": "", "organism_taxonomy": "", "organism_group": "Unknown"}
    url = f"https://lotus.naturalproducts.net/api/search/simple?query={urllib.parse.quote(inchikey)}"
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "SiderophoreML-Triage/1.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            nps = data.get("naturalProducts") or []
            if not nps:
                return {"compound_name": "", "lotus_id": "", "organism_taxonomy": "", "organism_group": "Unknown"}
            hit = nps[0]
            name = hit.get("traditional_name") or hit.get("name") or hit.get("iupac_name") or ""
            tax_str = _extract_lotus_taxonomy(hit)
            return {
                "compound_name": str(name)[:140],
                "lotus_id": str(hit.get("lotus_id") or ""),
                "organism_taxonomy": tax_str[:220],
                "organism_group": classify_organism_group(tax_str),
            }
        except Exception:
            time.sleep(0.25 * (attempt + 1))
    return {"compound_name": "", "lotus_id": "", "organism_taxonomy": "", "organism_group": "Unknown"}


def main():
    df = pd.read_csv(INPUT_CSV)
    tier1 = df[
        (df["xgb_prob"] >= 0.80)
        & (df["lr_prob"] >= 0.80)
        & (df["max_tanimoto"] >= 0.35)
    ].copy()

    inchikeys = []
    for smi in tier1["smiles"]:
        mol = Chem.MolFromSmiles(str(smi))
        inchikeys.append(Chem.MolToInchiKey(mol) if mol is not None else "")
    tier1["inchikey"] = inchikeys
    tier1["inchikey14"] = tier1["inchikey"].str[:14]
    tier1["novelty_sweet_spot"] = (tier1["max_tanimoto"] >= 0.35) & (tier1["max_tanimoto"] <= 0.60)

    unique_iks = [ik for ik in tier1["inchikey"].unique() if ik]
    ik_map = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futures = {ex.submit(query_lotus, ik): ik for ik in unique_iks}
        for fut in concurrent.futures.as_completed(futures):
            ik = futures[fut]
            ik_map[ik] = fut.result()

    tier1["compound_name"] = tier1["inchikey"].map(lambda x: ik_map.get(x, {}).get("compound_name", ""))
    tier1["lotus_id"] = tier1["inchikey"].map(lambda x: ik_map.get(x, {}).get("lotus_id", ""))
    tier1["organism_taxonomy"] = tier1["inchikey"].map(lambda x: ik_map.get(x, {}).get("organism_taxonomy", ""))
    tier1["organism_group"] = tier1["inchikey"].map(lambda x: ik_map.get(x, {}).get("organism_group", "Unknown"))

    group_priority = {"Microbial": 0, "Fungi": 1, "Unknown": 2, "Plant": 3, "Animal/Marine": 4}
    tier1["_prio"] = tier1["organism_group"].map(lambda g: group_priority.get(g, 5))
    tier1 = tier1.sort_values(
        by=["_prio", "novelty_sweet_spot", "xgb_prob"],
        ascending=[True, False, False],
    ).drop(columns=["_prio"])

    tier1.to_csv(OUTPUT_CSV, index=False)
    print(f"Tier-1 consensus candidates: {len(tier1)} (sweet spot: {int(tier1['novelty_sweet_spot'].sum())})", flush=True)
    print(tier1["organism_group"].value_counts().to_dict(), flush=True)
    print(f"Saved to {OUTPUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
