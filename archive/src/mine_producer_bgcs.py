"""Mine candidate siderophore BGCs, upstream iron-regulated promoter boxes (Fur / IdeR / GATA),
core biosynthetic enzymes, and co-localized transporters across producer RefSeq genomes + controls."""

import json
import re
from pathlib import Path
import pandas as pd

from validate_bgc_genomics import (
    DATA_DIR,
    RESULTS_DIR,
    classify_role,
    fetch_gb,
    parse_gb,
    scan_iron_boxes,
)


def parse_gbff_records(gbff_path: Path):
    """Stream multi-record GBFF file yielding (accession, definition, seq, cds_list_with_aa)."""
    buf = []
    with open(gbff_path, errors="replace") as f:
        for line in f:
            buf.append(line)
            if line.strip() == "//":
                txt = "".join(buf)
                buf = []
                acc_m = re.search(r"^ACCESSION\s+(\S+)", txt, re.M)
                def_m = re.search(r"^DEFINITION\s+(.+)", txt, re.M)
                acc = acc_m.group(1) if acc_m else "UNKNOWN"
                defn = def_m.group(1).strip() if def_m else ""
                seq, cds = _parse_gb_with_translation(txt)
                yield acc, defn, seq, cds


def _parse_gb_with_translation(gb_text: str) -> tuple[str, list[dict]]:
    origin_idx = gb_text.find("ORIGIN")
    if origin_idx == -1:
        seq = ""
        feat_txt = gb_text
    else:
        feat_txt = gb_text[:origin_idx]
        seq_lines = gb_text[origin_idx:].splitlines()[1:]
        seq = "".join(re.sub(r"[^acgtACGT]", "", l) for l in seq_lines).upper()

    cds_list = []
    lines = feat_txt.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"^\s{5}CDS\s+(.+)$", line)
        if m:
            loc_str = m.group(1).strip()
            while "(" in loc_str and ")" not in loc_str and i + 1 < len(lines):
                i += 1
                loc_str += lines[i].strip()
            strand = "-" if "complement" in loc_str else "+"
            nums = [int(x) for x in re.findall(r"(\d+)", loc_str)]
            if len(nums) >= 2:
                s, e = min(nums), max(nums)
            else:
                i += 1
                continue
            quals = {"locus_tag": "", "gene": "", "product": "", "protein_id": "", "translation": ""}
            j = i + 1
            while j < len(lines) and (lines[j].startswith("                     ") or lines[j].strip() == ""):
                ql = lines[j].strip()
                for qk in ("locus_tag", "gene", "product", "protein_id", "translation"):
                    qm = re.match(rf'^/{qk}="(.+)$', ql)
                    if qm:
                        val = qm.group(1)
                        while not val.endswith('"') and j + 1 < len(lines):
                            j += 1
                            val += lines[j].strip() if qk == "translation" else " " + lines[j].strip()
                        quals[qk] = val.rstrip('"')
                j += 1
            cds_list.append({"start": s, "end": e, "strand": strand, **quals})
            i = j
        else:
            i += 1
    return seq, cds_list


def scan_fungal_gata(seq: str, cds_list: list[dict]) -> list[dict]:
    """Scan -500..+50 bp upstream for fungal SreA/HapX extended GATA iron motif (ATCWGATAA)."""
    hits = []
    if not seq:
        return hits
    n = len(seq)
    pat = re.compile(r"ATC[AT]GATAA|TTATC[AT]GAT")
    for cds in cds_list:
        if cds["strand"] == "+":
            sub = seq[max(0, cds["start"] - 501) : min(n, cds["start"] + 50)]
        else:
            sub = seq[max(0, cds["end"] - 50) : min(n, cds["end"] + 500)]
        for m in pat.finditer(sub):
            hits.append({
                "locus_tag": cds["locus_tag"],
                "product": cds["product"],
                "box_type": "Fungal_SreA_GATA",
                "matched_seq": m.group(0),
                "mismatches": 0,
                "identity_pct": 100.0,
            })
    return hits


def find_best_siderophore_windows(gbff_path: Path, candidate_name: str, is_fungal: bool = False, max_windows: int = 2):
    """Find contigs/windows with highest co-localized siderophore enzyme + transporter density."""
    scored_windows = []
    for acc, defn, seq, cds in parse_gbff_records(gbff_path):
        if not cds:
            continue
        # Score 25-gene sliding windows (or full contig if <= 30 genes)
        roles = [classify_role(c["product"]) for c in cds]
        has_any_core = any(r.startswith("CORE_") for r in roles)
        if not has_any_core:
            continue
        step = 10
        win_size = 25
        for start_idx in range(0, max(1, len(cds) - win_size + 1), step):
            sub_cds = cds[start_idx : start_idx + win_size]
            sub_roles = roles[start_idx : start_idx + win_size]
            n_core_nis = sum(1 for r in sub_roles if "NIS" in r)
            n_core_nrps = sum(1 for r in sub_roles if "NRPS" in r)
            n_core_cat = sum(1 for r in sub_roles if "CATECHOLATE" in r)
            n_core_hyd = sum(1 for r in sub_roles if "HYDROXAMATE" in r)
            n_trans = sum(1 for r in sub_roles if r.startswith("TRANSPORT_") or r.startswith("EXPORT_"))
            # Bonus for candidate-specific pathway
            score = (
                3 * n_core_cat + 3 * n_core_nis + 2 * n_core_hyd + 1.5 * min(n_core_nrps, 3) + 2 * n_trans
            )
            if is_fungal:
                # Look for siderophore transporter / MirB / Sit1 / SidA / iron
                sid_kw = sum(1 for c in sub_cds if any(k in c["product"].lower() for k in ("siderophore", "mirb", "sit1", "sida", "ornithine", "iron")))
                score += 4 * sid_kw
            if score >= 6:
                scored_windows.append((score, acc, defn, seq, sub_cds, sub_roles))

    scored_windows.sort(key=lambda x: x[0], reverse=True)
    # Keep top distinct contigs/windows
    selected = []
    seen_acc_pos = []
    for item in scored_windows:
        score, acc, defn, seq, sub_cds, sub_roles = item
        s_bp, e_bp = sub_cds[0]["start"], sub_cds[-1]["end"]
        if any(a == acc and abs(s_bp - p) < 25000 for a, p in seen_acc_pos):
            continue
        seen_acc_pos.append((acc, s_bp))
        boxes = scan_iron_boxes(seq, sub_cds, max_mismatches=4)
        if is_fungal:
            boxes.extend(scan_fungal_gata(seq, sub_cds))
        selected.append({
            "candidate": candidate_name,
            "accession": acc,
            "window": f"{s_bp}..{e_bp}",
            "score": score,
            "cds": sub_cds,
            "roles": sub_roles,
            "boxes": boxes,
        })
        if len(selected) >= max_windows:
            break
    return selected


def main() -> None:
    results = []
    fasta_entries = []

    # 1. Previously cached Clavamate B & Azotobactin D + new Clavulanic Acid Negative Control
    clav_neg_gb = fetch_gb("NZ_CP027858.1", 1895000, 1925000, DATA_DIR / "s_clav_clavulanate_negctrl.gb")
    cached_loci = [
        ("Clavamate B / A (S. clavuligerus ATCC 27064)", "NZ_CP027858.1", "4428000..4452000", DATA_DIR / "s_clav_locus_des.gb"),
        ("Azotobactin D Positive Control (A. vinelandii DJ)", "CP001157.1", "2560619..2622439", DATA_DIR / "azotobactin_bgc2433.gb"),
        ("Clavulanic Acid BGC Negative Control (S. clavuligerus)", "NZ_CP027858.1", "1895000..1925000", DATA_DIR / "s_clav_clavulanate_negctrl.gb"),
    ]
    for cname, acc, win, path in cached_loci:
        seq, cds = _parse_gb_with_translation(path.read_text())
        roles = [classify_role(c["product"]) for c in cds]
        boxes = scan_iron_boxes(seq, cds, max_mismatches=4)
        results.append({"candidate": cname, "accession": acc, "window": win, "cds": cds, "roles": roles, "boxes": boxes})

    # 2. Scan S. hirsuta (Vanoxonin), Leptolyngbya (Leptazoline D), A. sydowii (14-OH-terezine D)
    genome_specs = [
        ("Vanoxonin (Saccharopolyspora hirsuta GCF_042899495.1)", DATA_DIR / "genomes/s_hirsuta/ncbi_dataset/data/GCF_042899495.1/genomic.gbff", False, 2),
        ("Leptazoline D (Leptolyngbya boryana GCF_002142475.1)", DATA_DIR / "genomes/leptolyngbya/ncbi_dataset/data/GCF_002142475.1/genomic.gbff", False, 2),
        ("14-hydroxyterezine D (Aspergillus sydowii GCF_001890705.1)", DATA_DIR / "genomes/a_sydowii/ncbi_dataset/data/GCF_001890705.1/genomic.gbff", True, 2),
    ]
    for cname, gbff, is_f, mw in genome_specs:
        wins = find_best_siderophore_windows(gbff, cname, is_fungal=is_f, max_windows=mw)
        results.extend(wins)

    # Summarize & extract key proteins (up to 4 per locus: core enzymes + transporters + neg ctrl proteins)
    summary = []
    for w in results:
        role_counts = {}
        kept_prots = []
        for c, r in zip(w["cds"], w["roles"]):
            if r != "OTHER":
                role_counts[r] = role_counts.get(r, 0) + 1
                if c.get("translation") and (r.startswith("CORE_") or r.startswith("TRANSPORT_") or r.startswith("EXPORT_")):
                    kept_prots.append((c, r))
            elif "clavulan" in w["candidate"].lower() and c.get("translation") and any(k in c["product"].lower() for k in ("clavamin", "clavulan", "cpe", "synthase")):
                kept_prots.append((c, "NEG_CTRL_NON_SID"))

        # Deduplicate kept_prots by role, max 5 per locus for fast BLASTp/HMMER verification
        seen_r = {}
        for c, r in kept_prots:
            if seen_r.get(r, 0) < 2 and len(fasta_entries) < 40:
                seen_r[r] = seen_r.get(r, 0) + 1
                tag = c["locus_tag"] or c["protein_id"] or f"prot_{len(fasta_entries)}"
                cand_short = w["candidate"].split("(")[0].strip().replace(" ", "_")
                fasta_entries.append(f">{cand_short}|{tag}|{r}|{c['product']}\n{c['translation']}\n")

        summary.append({
            "candidate": w["candidate"],
            "accession": w["accession"],
            "window": w["window"],
            "n_cds": len(w["cds"]),
            "role_counts": role_counts,
            "iron_boxes": w["boxes"][:10],
            "key_genes": [
                {"locus_tag": c["locus_tag"], "protein_id": c["protein_id"], "role": r, "product": c["product"]}
                for c, r in zip(w["cds"], w["roles"])
                if r != "OTHER" or "clavulan" in w["candidate"].lower()
            ][:20],
        })
        print(f"=== {w['candidate']} [{w['accession']}:{w['window']}] ===")
        print("  Roles:", role_counts)
        print("  Iron boxes:", len(w["boxes"]), [(b["box_type"], b["identity_pct"], b.get("locus_tag")) for b in w["boxes"][:4]])

    (DATA_DIR / "bgc_proteins.faa").write_text("".join(fasta_entries))
    (RESULTS_DIR / "genomic_loci_raw.json").write_text(json.dumps(summary, indent=2))
    print(f"\nExtracted {len(fasta_entries)} proteins to {DATA_DIR / 'bgc_proteins.faa'}")


if __name__ == "__main__":
    main()

