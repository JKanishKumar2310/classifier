"""Extract targeted producer BGC loci, scan Fur/IdeR/GATA promoters, and export key proteins for BLASTp."""

import json
import re
from pathlib import Path
from validate_bgc_genomics import DATA_DIR, RESULTS_DIR, classify_role, scan_iron_boxes
from mine_producer_bgcs import _parse_gb_with_translation, parse_gbff_records, scan_fungal_gata


def extract_window(gbff_path: Path, target_acc: str, start_bp: int, stop_bp: int):
    for acc, defn, seq, cds in parse_gbff_records(gbff_path):
        if acc == target_acc:
            win_cds = [c for c in cds if c["end"] >= start_bp and c["start"] <= stop_bp]
            return seq, win_cds
    return "", []


def main() -> None:
    targets = [
        ("Clavamate_B", "Streptomyces clavuligerus ATCC 27064", "NZ_CP027858.1:4428000..4452000", DATA_DIR / "s_clav_locus_des.gb", None, 4428000, 4452000, False),
        ("Vanoxonin_EntPathway", "Saccharopolyspora hirsuta GCF_042899495.1", "NZ_JBIAZY010000019:1..45000", DATA_DIR / "genomes/s_hirsuta/ncbi_dataset/data/GCF_042899495.1/genomic.gbff", "NZ_JBIAZY010000019", 1, 45000, False),
        ("Vanoxonin_Hydroxamate", "Saccharopolyspora hirsuta GCF_042899495.1", "NZ_JBIAZY010000005:1..55000", DATA_DIR / "genomes/s_hirsuta/ncbi_dataset/data/GCF_042899495.1/genomic.gbff", "NZ_JBIAZY010000005", 1, 55000, False),
        ("Vanoxonin_NRPS_Isochorismate", "Saccharopolyspora hirsuta GCF_042899495.1", "NZ_JBIAZY010000002:205000..440000", DATA_DIR / "genomes/s_hirsuta/ncbi_dataset/data/GCF_042899495.1/genomic.gbff", "NZ_JBIAZY010000002", 205000, 440000, False),
        ("Leptazoline_D_NRPS", "Leptolyngbya boryana GCF_002142475.1", "NZ_AP014640:224244..285439", DATA_DIR / "genomes/leptolyngbya/ncbi_dataset/data/GCF_002142475.1/genomic.gbff", "NZ_AP014640", 224244, 285439, False),
        ("14OH_terezine_D_SidC", "Aspergillus sydowii GCF_001890705.1", "NW_024467860:2505000..2545000", DATA_DIR / "genomes/a_sydowii/ncbi_dataset/data/GCF_001890705.1/genomic.gbff", "NW_024467860", 2505000, 2545000, True),
        ("14OH_terezine_D_MFS_Sid", "Aspergillus sydowii GCF_001890705.1", "NW_024467863:1615000..1645000", DATA_DIR / "genomes/a_sydowii/ncbi_dataset/data/GCF_001890705.1/genomic.gbff", "NW_024467863", 1615000, 1645000, True),
        ("Azotobactin_D_PosCtrl", "Azotobacter vinelandii DJ", "CP001157.1:2560619..2622439", DATA_DIR / "azotobactin_bgc2433.gb", None, 2560619, 2622439, False),
        ("Clavulanate_NegCtrl", "Streptomyces clavuligerus ATCC 27064", "NZ_CP027858.1:1895000..1925000", DATA_DIR / "s_clav_clavulanate_negctrl.gb", None, 1895000, 1925000, False),
    ]

    summary = []
    fasta_entries = []
    for cname, org, win_label, path, acc_filter, s_bp, e_bp, is_fungal in targets:
        if acc_filter is None:
            seq, cds = _parse_gb_with_translation(path.read_text())
        else:
            seq, cds = extract_window(path, acc_filter, s_bp, e_bp)

        roles = [classify_role(c["product"]) for c in cds]
        boxes_strict = scan_iron_boxes(seq, cds, max_mismatches=4)
        boxes_relaxed = scan_iron_boxes(seq, cds, max_mismatches=5)
        if is_fungal:
            gata = scan_fungal_gata(seq, cds)
            boxes_strict.extend(gata)
            boxes_relaxed.extend(gata)

        role_counts = {}
        key_genes = []
        picked_for_blast = 0
        for c, r in zip(cds, roles):
            if r != "OTHER":
                role_counts[r] = role_counts.get(r, 0) + 1
                key_genes.append({"locus_tag": c["locus_tag"], "protein_id": c["protein_id"], "role": r, "product": c["product"]})
            elif "negctrl" in cname.lower() and any(k in c["product"].lower() for k in ("clavamin", "cpe", "asparagine synthase")):
                key_genes.append({"locus_tag": c["locus_tag"], "protein_id": c["protein_id"], "role": "NEG_CTRL_NON_SID", "product": c["product"]})

        # Pick top representative core & transport proteins for SwissProt BLASTp (max 3 per locus)
        priority_roles = [
            "CORE_NIS_OR_SID_SYNTHETASE",
            "CORE_CATECHOLATE_PRECURSOR (EntC/B/A/E)",
            "CORE_NRPS",
            "CORE_HYDROXAMATE_TAILORING",
            "TRANSPORT_TONB_RECEPTOR",
            "TRANSPORT_OR_REDUCTION (ABC/FecCD/SIP)",
            "EXPORT_OR_IMPORT_MFS",
        ]
        if "negctrl" in cname.lower():
            for c in cds:
                if c.get("translation") and any(k in c["product"].lower() for k in ("clavamin", "cpe")):
                    tag = c["locus_tag"] or c["protein_id"]
                    fasta_entries.append(f">{cname}|{tag}|NEG_CTRL_NON_SID|{c['product']}\n{c['translation'][:1500]}\n")
                    picked_for_blast += 1
                    if picked_for_blast >= 2:
                        break
        else:
            seen_role_loc = set()
            for pr in priority_roles:
                for c, r in zip(cds, roles):
                    if r == pr and r not in seen_role_loc and c.get("translation"):
                        seen_role_loc.add(r)
                        tag = c["locus_tag"] or c["protein_id"]
                        # Truncate huge multi-modular NRPS > 1500 aa to first 1500 aa (still covers C-A-T domains cleanly!) for fast BLASTp
                        fasta_entries.append(f">{cname}|{tag}|{r}|{c['product']}\n{c['translation'][:1500]}\n")
                        picked_for_blast += 1
                        if picked_for_blast >= 3:
                            break
                if picked_for_blast >= 3:
                    break

        summary.append({
            "candidate": cname,
            "organism": org,
            "window": win_label,
            "n_cds": len(cds),
            "role_counts": role_counts,
            "boxes_mm4": boxes_strict[:10],
            "boxes_mm5": boxes_relaxed[:10],
            "key_genes": key_genes[:15],
        })
        print(f"=== {cname} [{win_label}] (n_cds={len(cds)}) ===")
        print("  Roles:", role_counts)
        print("  Boxes <=4mm:", [(b["box_type"], b["identity_pct"], b.get("locus_tag")) for b in boxes_strict[:4]])
        print("  Boxes <=5mm:", [(b["box_type"], b["identity_pct"], b.get("locus_tag")) for b in boxes_relaxed[:4]])

    (DATA_DIR / "bgc_proteins_key.faa").write_text("".join(fasta_entries))
    (RESULTS_DIR / "genomic_loci_raw.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {len(fasta_entries)} representative proteins to {DATA_DIR / 'bgc_proteins_key.faa'}")


if __name__ == "__main__":
    main()
