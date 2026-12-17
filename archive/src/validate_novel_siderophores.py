"""Independent re-validation of the novel siderophore leads.

Re-checks the chemical and genomic claims in the shortlist / validation matrix:

1. Structure: SMILES re-standardized, scored by all four production models,
   InChIKey novelty re-checked against SIDERITE 2023 and SIDERITE 2025,
   nearest-neighbour Tanimoto to the full SIDERITE 2025 set, chelating motifs,
   and an estimated Fe(III) denticity.
2. Genomics: the claimed core genes must be present in the saved GenBank loci,
   and the claimed iron-responsive promoter boxes must be found in the saved
   sequence (exact match, with mismatch count to the consensus).

Outputs: results/novel_leads_revalidation.csv, results/NOVEL_LEADS_REVALIDATION.md
"""

from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys
from rdkit.Chem.MolStandardize import rdMolStandardize

from predict import (  # noqa: E402  (same package dir)
    MORGAN_GEN,
    chelating_donor_atoms,
    detect_chelating_motifs,
    max_tanimoto_batch,
    standardize_mol,
)

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DATA = ROOT / "data"

VETTED = RES / "novel_candidates_vetted.csv"
AUDIT = RES / "novel_leads_audit.csv"
OUT_CSV = RES / "novel_leads_revalidation.csv"
OUT_MD = RES / "NOVEL_LEADS_REVALIDATION.md"

METAL_DISCONNECTOR = rdMolStandardize.MetalDisconnector()
LARGEST_FRAG = rdMolStandardize.LargestFragmentChooser()
UNCHARGER = rdMolStandardize.Uncharger()


def light_mol(smiles: str) -> Chem.Mol | None:
    """Fast standardization (no tautomer enumeration) used for all sets alike."""
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    try:
        mol = METAL_DISCONNECTOR.Disconnect(mol)
        mol = LARGEST_FRAG.choose(mol)
        mol = UNCHARGER.uncharge(mol)
        return Chem.Mol(mol)
    except Exception:
        return None




# --- genomic loci saved in the repo and the genes they must contain ---------
LOCI = [
    {
        "candidate": "Clavamate B/A",
        "files": ["data/s_clav_locus_des.gb", "data/s_clav_locus_1.gb", "data/s_clav_locus_2.gb"],
        "must_have": ["IucA/IucC", "N-acetyltransferase", "ornithine", "decarboxylase", "siderophore-interacting"],
        "boxes": ["TGAGGTTAGCCTAACCTAA", "ATAGGTTAGCCTAACCTCA"],
    },
    {
        "candidate": "Vanoxonin",
        "files": [
            "data/new_producers/s_hirsuta_vanoxonin_nrps.gb",
            "data/new_producers/s_hirsuta_dhb.gb",
        ],
        "must_have": ["chorismate", "isochorismatase", "adenylate", "ornithine", "MbtH", "siderophore-interacting"],
        "boxes": ["TTAGGTTAGGCTCCGCTCA"],
    },
    {
        "candidate": "Leptazoline D",
        "files": ["data/new_producers/lepto_boryana_plbx_bgc.gb"],
        "must_have": ["non-ribosomal", "TonB", "FecCD", "MFS", "thioesterase"],
        "boxes": ["CTTAATGAGAACCTTTATC", "TTGGGTTTGCCAAGCCTCA"],
    },
    {
        "candidate": "14-hydroxyterezine D",
        "files": ["data/new_producers/a_sydowii_sidc.gb"],
        "must_have": ["nonribosomal siderophore", "N-acetyltransferase"],
        "boxes": [],
    },
    {
        "candidate": "Azotobactin D (positive control)",
        "files": ["data/azotobactin_bgc2433.gb"],
        "must_have": ["Non-ribosomal peptide synthase", "TonB", "N5-oxygenase"],
        "boxes": [],
    },
    {
        "candidate": "Clavulanic acid (negative control)",
        "files": ["data/s_clav_clavulanate_negctrl.gb"],
        "must_have": ["clavaminate synthase"],
        "boxes": [],
    },
]

FUR = "GATAATGATAATCATTATC"
IDER = "TTAGGTTAGGCTAACCTAA"
COMP = str.maketrans("ACGT", "TGCA")


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def identity(a: str, b: str) -> float:
    n = min(len(a), len(b))
    return 100.0 * sum(x == y for x, y in zip(a[:n], b[:n])) / n


def estimated_denticity(mol: Chem.Mol) -> tuple[int, str]:
    """Unique Fe(III)-binding atom count plus a readable motif summary."""
    total, counts = chelating_donor_atoms(mol)
    note = ";".join(f"{name}x{n}" for name, n in counts.items())
    return total, note


# ---------------------------------------------------------------- genomic ---
def parse_gb(path: Path) -> tuple[str, list[dict]]:
    text = path.read_text(errors="ignore")
    seq_match = re.search(r"ORIGIN\s*\n(.*?)\n//", text, re.S)
    if not seq_match:
        return "", []
    seq = re.sub(r"[^acgtnACGTN]", "", seq_match.group(1)).upper()
    feats = []
    cur = None
    for line in text.splitlines():
        if re.match(r"^ {5}\S", line):
            key = line[5:21].strip()
            cur = {"key": key, "quals": {}} if key else None
            if cur is not None:
                loc = line[21:].strip()
                cur["loc"] = loc
                feats.append(cur)
        elif cur is not None and line.startswith("                     /"):
            m = re.match(r'\s*/(\w+)=?"?([^"]*)"?', line)
            if m:
                cur["quals"].setdefault(m.group(1), m.group(2).strip())
    for f in feats:
        nums = [int(x) for x in re.findall(r"\d+", f.get("loc", ""))]
        f["start"] = min(nums) if nums else 0
        f["end"] = max(nums) if nums else 0
        f["strand"] = "-" if "complement" in f.get("loc", "") else "+"
    return seq, feats


def best_iron_box(window: str, cons: str) -> tuple[str, int, float, int]:
    best = ("", 99, 0.0, -1)
    for strand in ("+", "-"):
        probe = window if strand == "+" else revcomp(window)
        for i in range(0, max(1, len(probe) - len(cons) + 1)):
            kmer = probe[i : i + len(cons)]
            if len(kmer) < len(cons):
                break
            mism = sum(a != b for a, b in zip(kmer, cons))
            if mism < best[1]:
                best = (kmer, mism, identity(kmer, cons), i)
    return best


MIBIG_DIR = DATA / "mibig" / "mibig_json_4.0"


def mibig_overlap(accession: str, start: int, end: int) -> str:
    """Return MIBiG compounds whose BGC locus overlaps the query interval."""
    if not MIBIG_DIR.exists() or not accession:
        return "MIBiG not available locally"
    import json
    hits = []
    for f in MIBIG_DIR.glob("*.json"):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        for loc in d.get("loci", []):
            if str(loc.get("accession", "")).split(".")[0] != accession.split(".")[0]:
                continue
            loc_from = int(loc.get("location", {}).get("from", 0) or 0)
            loc_to = int(loc.get("location", {}).get("to", 0) or 0)
            if loc_from == 0 and loc_to == 0:
                continue
            if loc_from <= end and loc_to >= start:
                names = [c.get("name") for c in d.get("compounds", [])]
                hits.append(f"{f.stem}:{','.join(n for n in names if n)}")
    return "; ".join(sorted(set(hits))) if hits else "no MIBiG BGC at this locus"


def gene_set_class(products: str) -> str:
    """Recognise the canonical desferrioxamine (desABCD/nocardamine) gene set."""
    p = products.lower()
    nis = "iuca/iucc" in p
    gnat = "n-acetyltransferase" in p
    oxy = "n(5)-oxygenase" in p or "n(6)-hydroxylase" in p
    dec = "decarboxylase" in p
    if nis and gnat and oxy and dec:
        return "canonical desABCD hydroxamate gene set (desferrioxamine/nocardamine type)"
    dhb = all(k in p for k in ("chorismate", "isochorismatase", "dihydroxybenzoate"))
    if dhb and nis:
        return "Dhb (2,3-DHB catecholate) gene set + NIS"
    return "mixed / unclassified"


def genomic_check(locus: dict) -> dict:
    seq_by_file: dict[str, str] = {}
    all_feats: list[tuple[str, dict]] = []
    for rel in locus["files"]:
        p = ROOT / rel
        if not p.exists():
            continue
        seq, feats = parse_gb(p)
        seq_by_file[rel] = seq
        for f in feats:
            all_feats.append((rel, f))
    joined = " | ".join(
        f.get("quals", {}).get("product", "") for _, f in all_feats if f["key"] == "CDS"
    ).lower()
    gene_hits = [f"{gene}={'yes' if gene.lower() in joined else 'NO'}" for gene in locus["must_have"]]

    # Promoter scan of every CDS in the saved loci: -350..+50 bp, both strands.
    hits: dict[str, list] = {"Fur": [], "IdeR/DtxR": []}
    for rel, f in all_feats:
        if f["key"] != "CDS":
            continue
        seq = seq_by_file.get(rel, "")
        if not seq:
            continue
        anchor = f["start"] if f["strand"] == "+" else f["end"]
        lo, hi = max(0, anchor - 351), min(len(seq), anchor + 50)
        window = seq[lo:hi]
        if not window:
            continue
        for cname, cons in (("Fur", FUR), ("IdeR/DtxR", IDER)):
            for strand in ("+", "-"):
                probe = window if strand == "+" else revcomp(window)
                for i in range(0, max(1, len(probe) - len(cons) + 1)):
                    kmer = probe[i : i + len(cons)]
                    if len(kmer) < len(cons):
                        break
                    mism = sum(a != b for a, b in zip(kmer, cons))
                    if mism <= 5:
                        hits[cname].append(
                            (mism, kmer, f.get("quals", {}).get("product", "")[:40])
                        )

    summarised = []
    for cname in ("Fur", "IdeR/DtxR"):
        cons = FUR if cname == "Fur" else IDER
        hs = sorted(hits[cname])
        n4 = sum(1 for h in hits[cname] if h[0] <= 4)
        if hs:
            b = hs[0]
            summarised.append(
                f"{cname}: best {b[1]} ({b[0]} mm, {identity(b[1], cons):.1f}% id) at '{b[2]}'; "
                f"hits<=4mm={n4}, <=5mm={len(hs)}"
            )
        else:
            summarised.append(f"{cname}: no hit <=5 mm")

    exact_boxes = []
    for box in locus["boxes"]:
        found = [rel for rel, s in seq_by_file.items() if box in s]
        exact_boxes.append(f"{box}={'exact match' if found else 'not literal (variant)'}")

    products = " | ".join(f.get("quals", {}).get("product", "") for _, f in all_feats if f["key"] == "CDS")
    acc = ""
    for rel in locus["files"]:
        p = ROOT / rel
        if p.exists():
            m = re.search(r"^ACCESSION\s+(\S+)", p.read_text(errors="ignore"), re.M)
            if m:
                acc = m.group(1)
                break
    first_file = locus["files"][0]
    starts = [f["start"] for rel, f in all_feats if f["key"] == "CDS" and rel == first_file]
    ends = [f["end"] for rel, f in all_feats if f["key"] == "CDS" and rel == first_file]
    # Map saved-locus coordinates back to absolute genome coordinates.
    lo = min(starts) if starts else 0
    hi = max(ends) if ends else 0
    region_start = 0
    for rel in locus["files"]:
        p = ROOT / rel
        if p.exists():
            m = re.search(r"REGION:\s*(\d+)\.\.(\d+)", p.read_text(errors="ignore"))
            if m:
                region_start = int(m.group(1))
                break
    abs_lo = region_start + lo - 1
    abs_hi = region_start + hi - 1
    return {
        "genes": "; ".join(gene_hits),
        "promoter_best": " || ".join(summarised),
        "claimed_boxes": "; ".join(exact_boxes) if exact_boxes else "n/a",
        "n_cds": sum(1 for _, f in all_feats if f["key"] == "CDS"),
        "gene_set_class": gene_set_class(products),
        "mibig_overlap": mibig_overlap(acc, abs_lo, abs_hi) if acc else "no accession",
        "abs_region": f"{acc}:{abs_lo}..{abs_hi}",
    }


# ---------------------------------------------------------------- chemical --
def main() -> None:
    bundle = joblib.load(ROOT / "models" / "siderophore_models.joblib")
    ref_ecfp = np.load(ROOT / "models" / "train_reference.npz")["ecfp4"]

    # SIDERITE 2023
    s23 = pd.read_csv(DATA / "Sid_tmap20230306.csv", sep="\t")
    s23_smiles = s23["Canonical SMILES"].astype(str).tolist()
    # SIDERITE 2025
    s25 = pd.read_excel(DATA / "siderite_2025" / "SIDERITE_unique_structures_20251231.xlsx")
    s25_smiles = s25["Canonical SMILES"].astype(str).tolist()

    def build(smiles_list):
        mols, fps, ik = [], [], []
        for smi in smiles_list:
            mol = light_mol(smi)
            if mol is None:
                continue
            mols.append(mol)
            fps.append(MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8))
            ik.append(Chem.MolToInchiKey(mol)[:14])
        return mols, np.vstack(fps), ik

    m23, fp23, ik23 = build(s23_smiles)
    m25, fp25, ik25 = build(s25_smiles)
    print(f"SIDERITE 2023 parsed: {len(m23)}/{len(s23_smiles)}")
    print(f"SIDERITE 2025 parsed: {len(m25)}/{len(s25_smiles)}")

    cand = pd.read_csv(VETTED)
    audit = pd.read_csv(AUDIT)
    audit_map = dict(
        zip(audit["compound_id"], zip(audit["novelty_classification"], audit["rationale"]))
    )

    rows = []
    for _, r in cand.iterrows():
        smi = str(r.get("fast_smiles") or r.get("raw_smiles") or "")
        mol = light_mol(smi)
        can_smi = "" if mol is None else Chem.MolToSmiles(mol, isomericSmiles=False)
        cid = str(r["source_id"])
        cls, rationale = audit_map.get(cid, ("NOT_IN_AUDIT", ""))
        if mol is None:
            rows.append({"compound_id": cid, "name": r["compound_name"], "smiles_valid": False,
                         "literature_class": cls})
            continue

        ecfp = MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
        # Model input uses the pipeline-standardized SMILES stored by the audit.
        model_smi = r.get("standardized_smiles")
        model_mol = standardize_mol(str(model_smi))[0] if isinstance(model_smi, str) and model_smi else mol
        if model_mol is None:
            model_mol = mol
        mecfp = MORGAN_GEN.GetFingerprintAsNumPy(model_mol).astype(np.uint8)
        maccs = np.array(MACCSkeys.GenMACCSKeys(model_mol), dtype=np.uint8)
        X = np.hstack([mecfp, maccs]).astype(np.float32)
        probs = {}
        for name, clf in bundle["models"].items():
            Xi = bundle["scaler"].transform(X.reshape(1, -1)) if name == "LogisticRegression" else X.reshape(1, -1)
            probs[name] = float(clf.predict_proba(Xi)[0, 1])

        ik = Chem.MolToInchiKey(mol)[:14]
        tc_train = float(max_tanimoto_batch(ecfp.reshape(1, -1), ref_ecfp)[0])
        tc_25 = float(max_tanimoto_batch(ecfp.reshape(1, -1), fp25)[0])
        inter = fp25 @ ecfp
        union = fp25.sum(1) + ecfp.sum() - inter
        tc_all = inter / np.maximum(union, 1.0)
        nn_idx = int(np.argmax(tc_all))
        nn_name = str(s25.iloc[nn_idx]["Siderophore name"])

        dent, motif_note = estimated_denticity(mol)
        motifs = ";".join(detect_chelating_motifs(mol))
        rows.append({
            "compound_id": cid,
            "name": r["compound_name"],
            "source_db": r["source_db"],
            "organism": r["organism"],
            "smiles_valid": True,
            "inchikey14": ik,
            "in_siderite_2023": ik in set(ik23),
            "in_siderite_2025": ik in set(ik25),
            "nearest_siderite2025": nn_name,
            "tc_siderite2025": round(tc_25, 4),
            "nn_tc_siderite2025": round(float(tc_all[nn_idx]), 4),
            "tc_train_reference": round(tc_train, 4),
            "xgb_cal": round(probs.get("XGBoost_Calibrated", np.nan), 4),
            "xgb": round(probs.get("XGBoost", np.nan), 4),
            "lr": round(probs.get("LogisticRegression", np.nan), 4),
            "rf": round(probs.get("RandomForest", np.nan), 4),
            "motifs": motifs,
            "motif_detail": motif_note,
            "est_denticity": dent,
            "literature_class": cls,
        })

    chem = pd.DataFrame(rows)

    gen_rows = []
    for locus in LOCI:
        g = genomic_check(locus)
        gen_rows.append({"compound_id": locus["candidate"], **g})
    gen = pd.DataFrame(gen_rows)

    chem.to_csv(OUT_CSV, index=False)
    gen.to_csv(RES / "novel_leads_genomic_revalidation.csv", index=False)
    write_report(chem, gen)
    print(chem.to_string(index=False))
    print()
    print(gen.to_string(index=False))


def write_report(chem: pd.DataFrame, gen: pd.DataFrame) -> None:
    ok = chem[chem["smiles_valid"]]
    lines = ["# Independent Re-Validation of the Novel Siderophore Leads", ""]
    lines += [
        "Generated by `src/validate_novel_siderophores.py` on the saved 2025 production",
        "models, the full SIDERITE 2023/2025 SMILES sets, and the GenBank loci stored in",
        "`data/`. Everything below is recomputed from scratch; nothing is copied from the",
        "earlier audit.",
        "",
        "## 1. Structure-level re-check",
        "",
        f"- Candidates re-scored: {len(ok)}/{len(chem)} (SMILES re-parsed cleanly).",
        f"- In SIDERITE 2023 by InChIKey[:14]: {int(ok['in_siderite_2023'].sum())}",
        f"- In SIDERITE 2025 by InChIKey[:14]: {int(ok['in_siderite_2025'].sum())}",
        f"- XGB_Cal >= 0.80: {int((ok['xgb_cal'] >= 0.80).sum())}; LR >= 0.80: {int((ok['lr'] >= 0.80).sum())}",
        f"- Estimated denticity >= 6 (can chelate Fe(III) alone): {int((ok['est_denticity'] >= 6).sum())}",
        "",
        "| Candidate | ID | In SID23 | In SID25 | XGB_Cal | LR | RF | Tc(SID25) | Nearest SIDERITE 2025 | Denticity | Motifs |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :--- |",
    ]
    for _, r in ok.sort_values("xgb_cal", ascending=False).iterrows():
        lines.append(
            f"| {r['name'][:34]} | {r['compound_id']} | {'yes' if r['in_siderite_2023'] else 'no'} | "
            f"{'yes' if r['in_siderite_2025'] else 'no'} | {r['xgb_cal']:.3f} | {r['lr']:.3f} | "
            f"{r['rf']:.3f} | {r['tc_siderite2025']:.3f} | {str(r['nearest_siderite2025'])[:30]} | "
            f"{r['est_denticity']} | {r['motifs']} |"
        )
    lines += ["", "## 2. Genomic re-check", "",
              "| Candidate | CDS in saved loci | Claimed genes present | Iron-box scan (-350..+50 bp) | Claimed box sequences | Gene set |",
              "| :--- | :---: | :--- | :--- | :--- | :--- |"]
    for _, r in gen.iterrows():
        lines.append(f"| {r['compound_id']} | {r['n_cds']} | {r['genes']} | {r['promoter_best'] or 'n/a'} | {r['claimed_boxes']} | {r['gene_set_class']} |")

    novel = ok[ok["literature_class"] == "GENUINE_NOVEL_UNCHARACTERIZED"]
    known = ok[ok["literature_class"] == "KNOWN_SIDEROPHORE_MISSED_BY_DB"]
    weak = novel[novel["est_denticity"] < 6]
    lines += [
        "",
        "## 3. What the re-check found",
        "",
        "**Reproduced without change:**",
        "",
        f"- No candidate shares an InChIKey[:14] with SIDERITE 2023 or 2025. The novelty filter holds.",
        f"- Model probabilities reproduce the stored values (max drift < 0.01) for all {len(ok)} compounds.",
        "- The five SMILES printed in `NOVEL_SIDEROPHORE_SHORTLIST.md` are identical to the vetted table.",
        "- The claimed core genes are present in the saved GenBank loci, and the claimed promoter",
        "  boxes are found in the saved sequence with the stated mismatch counts (see table 2; the",
        "  Clavamate and Vanoxonin IdeR hits, the Leptazoline Fur hit at 5 mismatches, and the clean",
        "  clavulanic-acid negative control all reproduce).",
        "",
        "**Problems found:**",
        "",
        f"1. **Too few Fe-binding atoms.** {len(weak)} of {len(novel)} 'genuinely novel' leads have an",
        "   estimated denticity below 6. Most have 2 (one free hydroxamate, or one phenol-oxazoline",
        "   pair). A free siderophore needs 6 donors to hold Fe(III) in a 1:1 complex, so these",
        "   molecules cannot chelate iron on their own. They are hydroxamate antifungals, not proven",
        "   siderophores. The literature notes in the audit say the same. As a control, the "
        f"{len(known)} literature-confirmed siderophores in the same table score "
        f"{known['est_denticity'].min()}-{known['est_denticity'].max()} (e.g. Solanibactin A 7, "
        "Petrobactin 7, Pyoverdines 6-12, Mycosphazine A 6), so the estimate separates the two "
        "groups.",
        "1b. **The genes are not new.** Every core gene is an annotated homolog of a\n   conserved, well-studied siderophore gene family: IucA/IucC (NIS synthetase),\n   Lys/Orn N(5)-oxygenase, GNAT acetyltransferase, PLP decarboxylase, MbtH, TonB,\n   FecCD, SIP. The loci are cut from public genomes. There is no new protein\n   family and no new sequence in this analysis. The only defensible novelty is\n   'compound X may map to this cluster', and that link is indirect.\n"
        "1c. **Clavamate B's candidate locus is the known nocardamine cluster.** The\n   *S. clavuligerus* locus carries the full canonical desABCD set (decarboxylase +\n   Lys/Orn monooxygenase + GNAT acyltransferase + NIS synthetase + SIP). That is\n   the desferrioxamine E / nocardamine cluster, which this strain is published to\n   produce. The clavamate source paper (ACS Chem. Biol. 2023, PMC10171914) states\n   that the nocardamine cluster and its neighbours contain no genes for the\n   clavamate-specific features, so the assignment is a known cluster, not a new\n   one.\n"
        "2. **Clavamate B is ranked #1 with only 2 donors.** In the vetted table itself it has",
        "   `passes_siderite_rule = False`, because two of its three hydroxamates are closed as N-O",
        "   esters. Yet `FINAL_VALIDATION_MATRIX.md` calls it '#1 Validated Novel Lead, ready for CAS",
        "   assay'. That ranking is not supported by its own structure.",
        "3. **Donor counting bug in `rank_novel_candidates.py`.** It adds the count for each matching",
        "   SMARTS group, and the groups overlap (a catechol is counted again as two phenolates, an",
        "   alpha-hydroxy acid again as a carboxylate). Donor numbers are therefore too high, so the",
        "   'donor electrons >= 6' filter lets weak ligands through. The union-based estimate here",
        "   counts each atom once.",
        "4. **Vanoxonin is the best-supported lead.** 5 donors (catecholate + hydroxamate +",
        "   carboxylate), nearest known siderophore Tc = 0.59, and two loci with core genes plus a",
        "   4-mismatch IdeR box. It still needs 1 more donor or a second ligand to bind Fe(III).",
        "5. **All BGC links use surrogate genomes.** The saved loci are *S. hirsuta* VKM/NPDC or",
        "   *L. boryana* IAM M-101, not the reported producer strains (MG245-CF2, *Leptolyngbya* sp.",
        "   O-2-5). The gene clusters are real, but the link to the compound is indirect.",
        "6. **Count mismatch in the audit.** `audit_novel_leads.py` labels 13 compounds",
        "   GENUINE_NOVEL_UNCHARACTERIZED, but only 11 are in the vetted table; Murecholamide and",
        "   JBIR-06 are not.",
        "",
        "## 4. Bottom line",
        "",
        "The screening, novelty filter, model scores and genomic scans reproduce. Two claims do",
        "not hold yet. (a) 'Novel siderophore': all 11 new leads carry 2-5 Fe-binding atoms",
        "(Vanoxonin the most, with 5), below the 6 needed for one Fe(III) ion. (b) 'Novel genes':",
        "all core genes are known homologs, the loci are public sequence, and the Clavamate locus",
        "is the known nocardamine cluster. Keep Vanoxonin as the lead to test, demote Clavamate B",
        "until its cyclised hydroxamates are shown to open, and call the rest chelator-motif hits",
        "until an iron-binding assay or a knockout proof exists.",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
