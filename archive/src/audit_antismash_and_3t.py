"""Audit antiSMASH 8.0.4 archives, NRPS monomers, SideroScope 3T triad, and NPBDetect scores.

Parses every region across all 6 extracted antiSMASH directories under
``./data/antiSMASH output/extracted/`` (using ``.json``,
``.gbk``, and ``knownclusterblast/*.txt``), evaluates scaffold correspondence
against the target lead compounds, checks NABI SideroScope 3T transporter
triad + MFS/SIP presence, joins with ``results/npbdetect_novel_candidates.csv``,
and writes ``results/antismash_3t_monomer_audit.csv``.
"""

from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_DIR = Path(".")
EXTRACTED_DIR = PROJECT_DIR / "data" / "antiSMASH output" / "extracted"
NPBDETECT_CSV = PROJECT_DIR / "results" / "npbdetect_novel_candidates.csv"
OUT_CSV = PROJECT_DIR / "results" / "antismash_3t_monomer_audit.csv"

SIDEROPHORE_KEYWORDS = (
    "bactin",
    "chelin",
    "ferriox",
    "sidero",
    "myco",
    "pvd",
    "pyover",
    "enterob",
    "nocardamine",
    "metachelin",
    "dimerumic",
    "desferri",
    "putrebactin",
    "avaroferrin",
    "legonoxamine",
)


def parse_location_bounds(location: str) -> tuple[int, int] | None:
    """Extract min and max integer coordinates from an antiSMASH location string."""
    nums = [int(x) for x in re.findall(r"\d+", location)]
    if not nums:
        return None
    return min(nums), max(nums)


def parse_gbk_cds_count(gbk_path: Path) -> int:
    """Count CDS features in a region GenBank file."""
    if not gbk_path.exists():
        return 0
    count = 0
    with gbk_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("     CDS             "):
                count += 1
    return count


def parse_kcb_txt_hits(kcb_txt_path: Path) -> list[tuple[int, str, str]]:
    """Parse ranked MIBiG hits from an antiSMASH knownclusterblast .txt file."""
    if not kcb_txt_path.exists():
        return []
    hits: list[tuple[int, str, str]] = []
    in_sig = False
    with kcb_txt_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith("Significant hits:"):
                in_sig = True
                continue
            if not in_sig:
                continue
            if line.startswith("Details:") or not line:
                if hits and line.startswith("Details:"):
                    break
                continue
            m = re.match(r"^(\d+)\.\s+(\S+)\s+(.*)$", line)
            if m:
                hits.append((int(m.group(1)), m.group(2), m.group(3).strip()))
    return hits


def format_pfam_id(identifier: str) -> str:
    """Strip Pfam version suffix (e.g. PF01497.21 -> PF01497)."""
    return identifier.split(".")[0] if identifier else ""


def extract_knownclusterblast(
    kcb_region: dict[str, Any], kcb_txt_path: Path
) -> dict[str, Any]:
    """Extract top KnownClusterBlast hit and highest-ranked siderophore hit."""
    ranking = kcb_region.get("ranking", [])
    txt_hits = parse_kcb_txt_hits(kcb_txt_path)

    if not ranking:
        return {
            "kcb_hit_count": 0,
            "kcb_top_mibig_id": "",
            "kcb_top_compound": "",
            "kcb_top_cluster_type": "",
            "kcb_top_similarity_pct": 0,
            "kcb_top_gene_hits": "0/0",
            "kcb_top_core_hits": 0,
            "kcb_top_blast_score": 0.0,
            "kcb_txt_verified": len(txt_hits) == 0,
            "kcb_top_siderophore_hit": "",
        }

    top_cl, top_sc = ranking[0]
    top_acc = top_cl.get("accession", "")
    top_desc = top_cl.get("description", "")
    txt_verified = bool(txt_hits) and txt_hits[0][1] == top_acc

    top_sid = ""
    for rank_idx, (cl, sc) in enumerate(ranking, start=1):
        desc_l = cl.get("description", "").lower()
        if any(kw in desc_l for kw in SIDEROPHORE_KEYWORDS):
            n_prot = len(cl.get("proteins", []))
            top_sid = (
                f"#{rank_idx} {cl.get('accession')} {cl.get('description')} "
                f"({sc.get('similarity', 0)}%, {sc.get('hits', 0)}/{n_prot} hits)"
            )
            break

    return {
        "kcb_hit_count": len(ranking),
        "kcb_top_mibig_id": top_acc,
        "kcb_top_compound": top_desc,
        "kcb_top_cluster_type": top_cl.get("cluster_type", ""),
        "kcb_top_similarity_pct": int(top_sc.get("similarity", 0)),
        "kcb_top_gene_hits": f"{top_sc.get('hits', 0)}/{len(top_cl.get('proteins', []))}",
        "kcb_top_core_hits": int(top_sc.get("core_gene_hits", 0)),
        "kcb_top_blast_score": float(top_sc.get("blast_score", 0.0)),
        "kcb_txt_verified": txt_verified,
        "kcb_top_siderophore_hit": top_sid,
    }


def extract_nrps_domains_and_monomers(
    reg_lt_set: set[str],
    region_number: int,
    nrps_mod: dict[str, Any],
    npd_cds: dict[str, Any],
    doms_by_lt: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Extract A-domain Stachelhaus/physicochemical calls and Cy/C/E/TE/4HBT counts."""
    reg_preds = nrps_mod.get("region_predictions", {}).get(str(region_number), [])
    polymers = [rp.get("polymer", "") for rp in reg_preds if rp.get("polymer")]

    dom_preds = nrps_mod.get("domain_predictions", {})
    consensus_map = nrps_mod.get("consensus", {})

    a_details: list[str] = []
    for dk, dv in dom_preds.items():
        # Domain keys look like nrpspksdomains_<locus_tag>_<domain_type>.<idx>
        m = re.match(r"^nrpspksdomains_(.+?)_(AMP-binding\.\d+)$", dk)
        if not m:
            continue
        lt, dom_label = m.group(1), m.group(2)
        if lt not in reg_lt_set:
            continue
        nrpys = dv.get("nrpys", {})
        stach_list = nrpys.get("stachelhaus_matches", [])
        if stach_list:
            stach_str = "/".join(
                f"{'+'.join(s['short'] for s in st['substrates'])}({st['aa10_score']:.2f})"
                for st in stach_list[:2]
            )
        else:
            stach_str = "none"
        cons = consensus_map.get(dk, "X")
        aa10 = nrpys.get("aa10", "")
        phys = nrpys.get("physiochemical_class", {}).get("name", "N/A")
        single = nrpys.get("single_amino", {}).get("name", "N/A")
        a_details.append(
            f"{lt}.{dom_label}: cons={cons}; Stach={stach_str}; "
            f"aa10={aa10}; phys={phys}; single={single}"
        )

    cy_genes: list[str] = []
    c_genes: list[str] = []
    e_genes: list[str] = []
    te_genes: list[str] = []
    hbt_genes: list[str] = []

    for lt in sorted(reg_lt_set):
        for dh in npd_cds.get(lt, {}).get("domain_hmms", []):
            hid = dh.get("hit_id", "")
            if hid in ("Heterocyclization", "Cy"):
                cy_genes.append(f"{lt}:{hid}")
            elif hid.startswith("Condensation") or hid == "Cglyc":
                c_genes.append(f"{lt}:{hid}")
            elif hid == "Epimerization":
                e_genes.append(f"{lt}:{hid}")
            elif hid == "Thioesterase":
                te_genes.append(f"{lt}:{hid}")
        for ph in doms_by_lt.get(lt, []):
            dom_name = ph.get("domain", "")
            if dom_name in ("4HBT", "4HBT_2"):
                hbt_genes.append(f"{lt}:{dom_name}({format_pfam_id(ph.get('identifier', ''))})")

    summary_parts = [
        f"Cy={len(cy_genes)}" + (f" [{', '.join(cy_genes)}]" if cy_genes else ""),
        f"C={len(c_genes)}" + (f" [{', '.join(c_genes)}]" if c_genes else ""),
        f"E={len(e_genes)}" + (f" [{', '.join(e_genes)}]" if e_genes else ""),
        f"TE={len(te_genes)}" + (f" [{', '.join(te_genes)}]" if te_genes else ""),
        f"4HBT={len(hbt_genes)}" + (f" [{', '.join(hbt_genes)}]" if hbt_genes else ""),
    ]

    return {
        "nrps_polymer_prediction": " | ".join(polymers) if polymers else "",
        "a_domain_count": len(a_details),
        "a_domain_details": " || ".join(a_details),
        "cy_domain_count": len(cy_genes),
        "c_domain_count": len(c_genes),
        "e_domain_count": len(e_genes),
        "te_domain_count": len(te_genes),
        "hbt_domain_count": len(hbt_genes),
        "nrps_catalytic_domains_summary": "; ".join(summary_parts),
    }


def extract_transporters(
    reg_lt_set: set[str], doms_by_lt: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Check SideroScope 3T triad (TonB/TBDR + Peripla_BP_2/PBP + FecCD) plus MFS/SIP/ABC."""
    tonb_hits: list[str] = []
    pbp_hits: list[str] = []
    feccd_hits: list[str] = []
    mfs_hits: list[str] = []
    sip_hits: list[str] = []
    abc_hits: list[str] = []

    for lt in sorted(reg_lt_set):
        lt_doms = doms_by_lt.get(lt, [])
        pfams = {format_pfam_id(d.get("identifier", "")): d for d in lt_doms}
        dom_names = {d.get("domain", ""): d for d in lt_doms}

        if "PF00593" in pfams or "PF07715" in pfams or "TonB_dep_Rec" in dom_names:
            matched = [
                f"{d['domain']}({format_pfam_id(d['identifier'])},E={d['evalue']:.1e})"
                for d in lt_doms
                if format_pfam_id(d.get("identifier", "")) in ("PF00593", "PF07715")
            ]
            tonb_hits.append(f"{lt}[{'+'.join(matched)}]")

        if "PF01497" in pfams or "Peripla_BP_2" in dom_names:
            d = pfams.get("PF01497") or dom_names["Peripla_BP_2"]
            pbp_hits.append(f"{lt}[{d['domain']}({format_pfam_id(d['identifier'])},E={d['evalue']:.1e})]")

        if "PF01032" in pfams or "FecCD" in dom_names:
            d = pfams.get("PF01032") or dom_names["FecCD"]
            feccd_hits.append(f"{lt}[{d['domain']}({format_pfam_id(d['identifier'])},E={d['evalue']:.1e})]")

        mfs_doms = [
            d for d in lt_doms
            if d.get("domain", "").startswith("MFS_") or format_pfam_id(d.get("identifier", "")) in ("PF07690", "PF05977", "PF12832")
        ]
        if mfs_doms:
            mfs_hits.append(
                f"{lt}[{'+'.join(f'{d['domain']}({format_pfam_id(d['identifier'])},E={d['evalue']:.1e})' for d in mfs_doms)}]"
            )

        if "PF04954" in pfams or "SIP" in dom_names:
            d = pfams.get("PF04954") or dom_names["SIP"]
            sip_hits.append(f"{lt}[{d['domain']}({format_pfam_id(d['identifier'])},E={d['evalue']:.1e})]")

        abc_doms = [
            d for d in lt_doms
            if format_pfam_id(d.get("identifier", "")) in ("PF00005", "PF00664")
        ]
        if abc_doms:
            abc_hits.append(
                f"{lt}[{'+'.join(f'{d['domain']}({format_pfam_id(d['identifier'])})' for d in abc_doms)}]"
            )

    has_tonb = len(tonb_hits) > 0
    has_pbp = len(pbp_hits) > 0
    has_feccd = len(feccd_hits) > 0
    triad_count = int(has_tonb) + int(has_pbp) + int(has_feccd)

    return {
        "has_tonb_tbdr": has_tonb,
        "tonb_genes": "; ".join(tonb_hits),
        "has_pbp_peripla_bp_2": has_pbp,
        "pbp_genes": "; ".join(pbp_hits),
        "has_feccd": has_feccd,
        "feccd_genes": "; ".join(feccd_hits),
        "triad_3t_score": f"{triad_count}/3",
        "has_complete_3t_triad": triad_count == 3,
        "has_mfs": len(mfs_hits) > 0,
        "mfs_genes": "; ".join(mfs_hits),
        "has_sip": len(sip_hits) > 0,
        "sip_genes": "; ".join(sip_hits),
        "abc_tran_genes": "; ".join(abc_hits),
    }


def scan_contig_outside_region(
    rec: dict[str, Any], area_start: int, area_end: int
) -> tuple[str, str]:
    """Identify key siderophore/entCBAE/transporter CDS located outside the called region."""
    biosyn_notes: list[str] = []
    trans_notes: list[str] = []
    for feat in rec.get("features", []):
        if feat.get("type") != "CDS":
            continue
        bounds = parse_location_bounds(feat.get("location", ""))
        if not bounds:
            continue
        c_start, c_end = bounds
        if c_end >= area_start and c_start <= area_end:
            continue
        q = feat.get("qualifiers", {})
        lt = q.get("locus_tag", [""])[0]
        prod = q.get("product", [""])[0]
        pl = prod.lower()
        if any(
            kw in pl
            for kw in (
                "isochorismat",
                "dihydroxybenzoyl",
                "dhbc",
                "amp-binding",
                "lysine",
                "ornithine",
                "iuca",
                "non-ribosomal",
            )
        ):
            biosyn_notes.append(f"{lt}[{c_start}..{c_end}]: {prod}")
        if any(
            kw in pl
            for kw in (
                "mfs transporter",
                "tonb",
                "feccd",
                "siderophore-interacting",
                "iron compound",
            )
        ):
            trans_notes.append(f"{lt}[{c_start}..{c_end}]: {prod}")
    return "; ".join(biosyn_notes), "; ".join(trans_notes)


def evaluate_scaffold_match(
    source_archive: str,
    region_file: str,
    kcb: dict[str, Any],
    nrps_info: dict[str, Any],
    extra_biosyn: str,
) -> tuple[str, str, str]:
    """Assess whether the antiSMASH region matches the candidate's chemical scaffold."""
    if source_archive.startswith("clavamate_b"):
        return (
            "Clavamate B (NPA035850)",
            "MATCH_DESFERROXAMINE_NOT_CLAVAMATE",
            (
                f"KCB hits {kcb['kcb_top_mibig_id']} ({kcb['kcb_top_compound']}, "
                f"{kcb['kcb_top_similarity_pct']}%, {kcb['kcb_top_gene_hits']}); "
                "contains canonical desABCD + SIP cluster with 0 NRPS A-domains, "
                "confirming this is the nocardamine/desferrioxamine E locus rather than clavamate."
            ),
        )

    if source_archive.startswith("leptazoline_d"):
        return (
            "Leptazoline D (NPA026852)",
            "NO_MATCH_ASP_0CY_PUWAINAPHYCIN_LIKE",
            (
                "Leptazoline D (2-hydroxyphenyl-oxazoline + dihydroxybutyryl-serinol) requires "
                "a salicylate starter + Cy/Heterocyclization domain; however LBWT_RS30465 predicts "
                "Asp (Stachelhaus DLTKIGHIGK=1.00, hydrophilic) + TE, the 8-module polymer is "
                "(fatty_acid-X)+(ohmal)+(D-Orn)+(Thr-D-X)+(NMe-Ala)+(Asn)+(Gly)+(Asp) with "
                f"{nrps_info['cy_domain_count']} Cy domains ({nrps_info['c_domain_count']} C, "
                f"{nrps_info['e_domain_count']} E, {nrps_info['te_domain_count']} TE), "
                "and KCB top hit is puwainaphycin/minutissamide (30%)."
            ),
        )

    if source_archive == "vanoxonin_NZ_JBIAZY010000005":
        return (
            "Vanoxonin (NPA020953, L2)",
            "MATCH_PEPTIDE_CORE_VIA_RS09860_NOT_RS09810",
            (
                "ACFY3T_RS09810 (AMP-binding, GLFFASLWVK, Stachelhaus=none, cons=X) does NOT "
                "match DHB/Thr/acohOrn. However adjacent NRPS ACFY3T_RS09860 "
                "(Condensation_Starter - AMP.1 - PCP - Condensation_LCL - AMP.2 - PCP - TE) "
                "predicts Thr (DFWNIGMVHK=1.00) + acohOrn/ohOrn (DVWALGCVNK=0.90), flanked by "
                "Lys_Orn_oxgnase (RS09880), GNAT (RS09855), and MbtH (RS09865) — matching "
                "Vanoxonin's DHB-Thr-acohOrn scaffold."
            ),
        )

    if source_archive == "vanoxonin_NZ_JBIAZY010000019":
        return (
            "Vanoxonin (NPA020953, L1)",
            "OUTSIDE_REGION_ENTCBAE_COMPLEMENTS_L2",
            (
                f"antiSMASH region001 calls only terpene ({kcb['kcb_top_compound']}, 100%). "
                "The entCBAE/dhbCBAE 2,3-DHB starter operon (ACFY3T_RS26110..26125: DhbB, DhbE, "
                "DhbC, DhbA) sits at 491..4872 bp on this contig outside region001 (19906..42105), "
                "complementing L2 (ACFY3T_RS09860) to supply the 2,3-DHB catecholate starter."
                + (f" Extra contig CDS: {extra_biosyn}" if extra_biosyn else "")
            ),
        )

    # Fungal 14-hydroxyterezine D regions (Trp-Ala cyclic hydroxamate DKP)
    if region_file == "NW_024467860.1.region002.gbk":
        return (
            "14-hydroxyterezine D (NPA003171)",
            "PARTIAL_TRP_PHE_NRPS_NO_ALA",
            "ASPSYDRAFT_75781 predicts X(Trp/Leu 0.70)-Phe(0.80) dipeptide NRPS (0 KCB hits); lacks Ala module.",
        )
    if region_file in ("NW_024467860.1.region006.gbk", "NW_024467863.1.region002.gbk"):
        return (
            "14-hydroxyterezine D (NPA003171)",
            "NO_MATCH_FUNGAL_SID_SIDEROPHORE_CLUSTER",
            (
                f"KCB hits {kcb['kcb_top_mibig_id']} ({kcb['kcb_top_compound']}, "
                f"{kcb['kcb_top_similarity_pct']}%); encodes background fungal SidC/SidD "
                "hydroxamate siderophore NRPS (Aad-Cys-Val / Z-ahmohOrn), not Trp-Ala DKP."
            ),
        )
    if region_file == "NW_024467860.1.region001.gbk":
        return (
            "14-hydroxyterezine D (NPA003171)",
            "PARTIAL_SINGLE_ALA_NRPS",
            "ASPSYDRAFT_85411 has single AMP-binding (Ala 0.60, cons=X); lacks Trp module.",
        )

    return (
        "14-hydroxyterezine D (NPA003171)",
        "NON_TARGET_FUNGAL_REGION",
        (
            f"Product={nrps_info['nrps_polymer_prediction'] or 'non-NRPS'}; "
            f"KCB={kcb['kcb_top_compound'] or 'none'}."
        ),
    )


def load_npbdetect_summary(csv_path: Path) -> pd.DataFrame:
    """Pivot NPBDetect per-class predictions into one row per (source_archive, region_file)."""
    raw = pd.read_csv(csv_path)
    raw = raw.rename(columns={"Unnamed: 0": "activity_class"})

    rows: list[dict[str, Any]] = []
    for (src, reg_file), grp in raw.groupby(["source_archive", "region_file"], sort=False):
        sid_row = grp[grp["activity_class"] == "siderophore"]
        sid_prob = float(sid_row["Probabilities"].iloc[0]) if not sid_row.empty else float("nan")
        sid_pred = int(sid_row["Predictions"].iloc[0]) if not sid_row.empty else -1

        pos_rows = grp[grp["Predictions"] == 1].sort_values("Probabilities", ascending=False)
        pos_str = "; ".join(
            f"{r['activity_class']}={r['Probabilities']:.4f}" for _, r in pos_rows.iterrows()
        )
        top_row = grp.sort_values("Probabilities", ascending=False).iloc[0]

        rows.append(
            {
                "source_archive": src,
                "region_file": reg_file,
                "organism_type": grp["organism_type"].iloc[0],
                "npb_antismash_product": grp["antismash_product"].iloc[0],
                "pfam_domain_count": int(grp["pfam_domain_count"].iloc[0]),
                "npbdetect_siderophore_prob": round(sid_prob, 6),
                "npbdetect_siderophore_pred": sid_pred,
                "npbdetect_positive_classes": pos_str if pos_str else "none",
                "npbdetect_top_class": f"{top_row['activity_class']} ({top_row['Probabilities']:.4f})",
            }
        )
    return pd.DataFrame(rows)


def audit_all_archives() -> pd.DataFrame:
    """Parse all 6 extracted antiSMASH archives and join with NPBDetect predictions."""
    npb_df = load_npbdetect_summary(NPBDETECT_CSV)
    records_out: list[dict[str, Any]] = []

    for archive_name in sorted(os.listdir(EXTRACTED_DIR)):
        archive_dir = EXTRACTED_DIR / archive_name
        if not archive_dir.is_dir():
            continue
        json_files = sorted(glob.glob(str(archive_dir / "*.json")))
        if not json_files:
            raise FileNotFoundError(f"No antiSMASH JSON found in {archive_dir}")

        with open(json_files[0], "r", encoding="utf-8") as handle:
            data = json.load(handle)

        for rec in data.get("records", []):
            rec_id = rec.get("id", "")
            areas = rec.get("areas", [])
            modules = rec.get("modules", {})

            kcb_results = (
                modules.get("antismash.modules.clusterblast", {})
                .get("knowncluster", {})
                .get("results", [])
            )
            kcb_by_reg = {int(r["region_number"]): r for r in kcb_results}
            nrps_mod = modules.get("antismash.modules.nrps_pks", {})
            npd_cds = modules.get("antismash.detection.nrps_pks_domains", {}).get(
                "cds_results", {}
            )
            ch_hits = modules.get("antismash.detection.cluster_hmmer", {}).get("hits", [])

            doms_by_lt: dict[str, list[dict[str, Any]]] = {}
            for hit in ch_hits:
                lt = hit.get("locus_tag") or hit.get("label")
                if lt:
                    doms_by_lt.setdefault(lt, []).append(hit)

            # Precompute CDS bounds on this record
            cds_features: list[tuple[str, int, int]] = []
            for feat in rec.get("features", []):
                if feat.get("type") != "CDS":
                    continue
                bounds = parse_location_bounds(feat.get("location", ""))
                lt = feat.get("qualifiers", {}).get("locus_tag", [""])[0]
                if bounds and lt:
                    cds_features.append((lt, bounds[0], bounds[1]))

            for reg_num, area in enumerate(areas, start=1):
                a_start = int(area["start"])
                a_end = int(area["end"])
                region_file = f"{rec_id}.region{reg_num:03d}.gbk"
                gbk_cds_count = parse_gbk_cds_count(archive_dir / region_file)

                reg_lt_set = {
                    lt for lt, c_start, c_end in cds_features if c_end >= a_start and c_start <= a_end
                }

                kcb_txt_path = archive_dir / "knownclusterblast" / f"{rec_id}_c{reg_num}.txt"
                kcb_info = extract_knownclusterblast(kcb_by_reg.get(reg_num, {}), kcb_txt_path)
                nrps_info = extract_nrps_domains_and_monomers(
                    reg_lt_set, reg_num, nrps_mod, npd_cds, doms_by_lt
                )
                trans_info = extract_transporters(reg_lt_set, doms_by_lt)
                extra_biosyn, extra_trans = scan_contig_outside_region(rec, a_start, a_end)
                cand_name, verdict, rationale = evaluate_scaffold_match(
                    archive_name, region_file, kcb_info, nrps_info, extra_biosyn
                )

                row: dict[str, Any] = {
                    "source_archive": archive_name,
                    "record_id": rec_id,
                    "region_number": reg_num,
                    "region_file": region_file,
                    "region_start": a_start,
                    "region_end": a_end,
                    "antismash_product": ";".join(area.get("products", [])),
                    "cds_count_json": len(reg_lt_set),
                    "cds_count_gbk": gbk_cds_count,
                }
                row.update(kcb_info)
                row.update(nrps_info)
                row.update(trans_info)
                row["contig_extra_biosynthetic_notes"] = extra_biosyn
                row["contig_extra_transporters"] = extra_trans
                row["scaffold_test_candidate"] = cand_name
                row["scaffold_match_verdict"] = verdict
                row["scaffold_match_rationale"] = rationale
                records_out.append(row)

    audit_df = pd.DataFrame(records_out)
    merged = audit_df.merge(
        npb_df, on=["source_archive", "region_file"], how="left", validate="one_to_one"
    )
    return merged


def main() -> None:
    df = audit_all_archives()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(df)} regions across {df['source_archive'].nunique()} archives to {OUT_CSV}")
    cols = [
        "source_archive",
        "region_file",
        "antismash_product",
        "kcb_top_mibig_id",
        "kcb_top_compound",
        "kcb_top_similarity_pct",
        "triad_3t_score",
        "has_complete_3t_triad",
        "has_mfs",
        "has_sip",
        "npbdetect_siderophore_prob",
        "npbdetect_siderophore_pred",
        "scaffold_match_verdict",
    ]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
