"""Perform the 3-step genomic siderophore BGC validation on producer loci:
1. Scan upstream promoters (-350 to +50 bp) for 19-bp Fur boxes (5'-GATAATGATAATCATTATC-3')
   and Actinomycete 19-bp IdeR/DtxR iron boxes (5'-TTAGGTTAGGCTAACCTAA-3').
2. Identify core biosynthetic enzymes (NRPS A/C/T, NIS IucA/IucC, EntC-EntB-EntA, N-monooxygenase).
3. Identify co-localized transport/export genes (TonB-dependent receptors, ABC/FepB/FhuD, MFS exporters).
"""

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FUR_CONSENSUS = "GATAATGATAATCATTATC"       # 19 bp (Gram-negative Fur box)
IDER_CONSENSUS = "TTAGGTTAGGCTAACCTAA"      # 19 bp (Actinomycete IdeR / DtxR box)

COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")


def revcomp(seq: str) -> str:
    return seq.translate(COMPLEMENT)[::-1]


def fetch_gb(acc: str, start: int, stop: int, out_path: Path) -> str:
    if out_path.exists() and out_path.stat().st_size > 1000:
        return out_path.read_text()
    url = (
        f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
        f"db=nuccore&id={urllib.parse.quote(acc)}&seq_start={start}&seq_stop={stop}"
        f"&rettype=gbwithparts&retmode=text"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "SiderophoreML-Genomics/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        txt = resp.read().decode("utf-8", errors="replace")
    out_path.write_text(txt)
    time.sleep(0.5)
    return txt


def parse_gb(gb_text: str) -> tuple[str, list[dict]]:
    """Extract DNA sequence and CDS features (start, end, strand, locus_tag, gene, product)."""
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
            # Collect multi-line location if open paren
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
            quals = {"locus_tag": "", "gene": "", "product": ""}
            j = i + 1
            while j < len(lines) and (lines[j].startswith("                     ") or lines[j].strip() == ""):
                ql = lines[j].strip()
                for qk in ("locus_tag", "gene", "product"):
                    qm = re.match(rf'^/{qk}="(.+)$', ql)
                    if qm:
                        val = qm.group(1)
                        while not val.endswith('"') and j + 1 < len(lines):
                            j += 1
                            val += " " + lines[j].strip()
                        quals[qk] = val.rstrip('"')
                j += 1
            cds_list.append({"start": s, "end": e, "strand": strand, **quals})
            i = j
        else:
            i += 1
    return seq, cds_list


def scan_iron_boxes(seq: str, cds_list: list[dict], max_mismatches: int = 4) -> list[dict]:
    """Scan -350 to +50 bp upstream of each CDS for 19-bp Fur and IdeR/DtxR boxes."""
    hits = []
    if not seq:
        return hits
    n = len(seq)
    targets = [
        ("Fur_box", FUR_CONSENSUS),
        ("Fur_box_RC", revcomp(FUR_CONSENSUS)),
        ("IdeR_DtxR_box", IDER_CONSENSUS),
        ("IdeR_DtxR_box_RC", revcomp(IDER_CONSENSUS)),
    ]
    for cds in cds_list:
        if cds["strand"] == "+":
            u_start = max(0, cds["start"] - 1 - 350)
            u_end = min(n, cds["start"] - 1 + 50)
        else:
            u_start = max(0, cds["end"] - 50)
            u_end = min(n, cds["end"] + 350)
        sub = seq[u_start:u_end]
        if len(sub) < 19:
            continue
        for pos in range(len(sub) - 18):
            kmer = sub[pos : pos + 19]
            for box_name, pat in targets:
                mm = sum(1 for a, b in zip(kmer, pat) if a != b)
                if mm <= max_mismatches:
                    hits.append({
                        "locus_tag": cds["locus_tag"],
                        "gene": cds["gene"],
                        "product": cds["product"],
                        "strand": cds["strand"],
                        "box_type": box_name.replace("_RC", ""),
                        "mismatches": mm,
                        "identity_pct": round((19 - mm) / 19 * 100, 1),
                        "matched_seq": kmer,
                        "rel_offset_bp": (u_start + pos) - (cds["start"] - 1) if cds["strand"] == "+" else (cds["end"] - (u_start + pos + 19)),
                    })
    # Keep best hit per (locus_tag, box_type)
    if not hits:
        return []
    hdf = pd.DataFrame(hits).sort_values("mismatches").drop_duplicates(subset=["locus_tag", "start" if "start" in hits[0] else "gene", "product", "box_type"])
    return hdf.to_dict(orient="records")


def classify_role(product: str) -> str:
    p = product.lower()
    if any(k in p for k in ("iuca/iucc", "siderophore biosynthesis", "desferrioxamine", "siderophore peptide synthase")):
        return "CORE_NIS_OR_SID_SYNTHETASE"
    if any(k in p for k in ("non-ribosomal peptide", "nonribosomal", "nrps", "adenylation", "condensation", "thioesterase", "mbth")):
        return "CORE_NRPS"
    if any(k in p for k in ("isochorismate", "isochorismatase", "2,3-dihydro", "enterobactin", "salicylate")) or re.search(r"\bent[abce]\b|\bdhb[abce]\b", p):
        return "CORE_CATECHOLATE_PRECURSOR (EntC/B/A/E)"
    if any(k in p for k in ("monooxygenase", "n5-oxygenase", "n(5)-oxygenase", "lysine n(6)", "lysine n6", "decarboxylase", "acetyltransferase")):
        return "CORE_HYDROXAMATE_TAILORING"
    if "tonb-dependent" in p:
        return "TRANSPORT_TONB_RECEPTOR"
    if any(k in p for k in ("abc transporter", "substrate-binding", "permease", "feccd", "fhu", "fep", "iron-siderophore", "siderophore-interacting", "ferric")):
        return "TRANSPORT_OR_REDUCTION (ABC/FecCD/SIP)"
    if "mfs" in p or "major facilitator" in p or "efflux" in p or "siderophore iron transporter" in p:
        return "EXPORT_OR_IMPORT_MFS"
    if any(k in p for k in ("sigma factor", "regulator", "ider", "dtxr", "srea", "transcriptional")) or re.search(r"\bfur\b", p):
        return "REGULATOR"
    return "OTHER"


def check_ncbi_organism(org_query: str) -> dict:
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
        f"db=nuccore&term={urllib.parse.quote(org_query)}&retmax=5&retmode=json"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SiderophoreML-Genomics/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            d = json.loads(resp.read().decode("utf-8"))
        time.sleep(0.5)
        res = d.get("esearchresult", {})
        return {"count": int(res.get("count", 0)), "ids": res.get("idlist", [])}
    except Exception as e:
        return {"count": -1, "ids": [], "error": str(e)}


def main() -> None:
    loci = [
        {
            "candidate": "Clavamate B / A (Nocardamine-crosstalk locus)",
            "organism": "Streptomyces clavuligerus ATCC 27064 (Gram+ Actinomycete)",
            "accession": "NZ_CP027858.1",
            "start": 4428000,
            "stop": 4452000,
            "cache": DATA_DIR / "s_clav_locus_des.gb",
        },
        {
            "candidate": "S. clavuligerus Tandem IucA/IucC Locus 1",
            "organism": "Streptomyces clavuligerus ATCC 27064 (Gram+ Actinomycete)",
            "accession": "NZ_CP027858.1",
            "start": 1,
            "stop": 32000,
            "cache": DATA_DIR / "s_clav_locus_1.gb",
        },
        {
            "candidate": "S. clavuligerus IucA/IucC Locus 2",
            "organism": "Streptomyces clavuligerus ATCC 27064 (Gram+ Actinomycete)",
            "accession": "NZ_CP027858.1",
            "start": 1285000,
            "stop": 1312000,
            "cache": DATA_DIR / "s_clav_locus_2.gb",
        },
        {
            "candidate": "Azotobactin D (BGC0002433 Positive Control)",
            "organism": "Azotobacter vinelandii DJ (Gram- Proteobacterium)",
            "accession": "CP001157.1",
            "start": 2560619,
            "stop": 2622439,
            "cache": DATA_DIR / "azotobactin_bgc2433.gb",
        },
    ]

    all_genes = []
    md_lines = [
        "# Genomic BGC Validation Report (Promoter Iron Boxes, Core Enzymes & Co-localized Transporters)",
        "",
        "> **Senior Bioinformatician Note on Gram-Negative vs. Gram-Positive Rules:**",
        "> - **Promoters:** Gram-negative Proteobacteria (*Azotobacter*, *Pseudomonas*, *Vibrio*) use the AT-rich 19-bp **Fur box** (`5'-GATAATGATAATCATTATC-3'`), whereas high-GC Gram-positive Actinomycetes (*Streptomyces clavuligerus*, *Saccharopolyspora hirsuta*) use the 19-bp **IdeR/DtxR iron box** (`5'-TTAGGTTAGGCTAACCTAA-3'`).",
        "> - **Transport:** Gram-negative clusters carry **TonB-dependent outer-membrane receptors**; Actinomycetes lack an outer membrane and instead use **lipoprotein substrate-binding proteins (`FhuD`-like) + ABC permeases + MFS exporters + siderophore-interacting proteins (`SIP`)**.",
        "",
    ]

    for loc in loci:
        gb_txt = fetch_gb(loc["accession"], loc["start"], loc["stop"], loc["cache"])
        seq, cds_list = parse_gb(gb_txt)
        boxes = scan_iron_boxes(seq, cds_list, max_mismatches=4)

        roles_summary = {}
        for c in cds_list:
            role = classify_role(c["product"])
            c["role"] = role
            c["candidate"] = loc["candidate"]
            c["accession"] = loc["accession"]
            all_genes.append(c)
            if role != "OTHER":
                roles_summary.setdefault(role, []).append(f"{c['locus_tag']} ({c['product']})")

        md_lines.append(f"## {loc['candidate']} — `{loc['accession']}:{loc['start']}..{loc['stop']}`")
        md_lines.append(f"- **Organism:** {loc['organism']}")
        md_lines.append(f"- **Total CDS in window:** {len(cds_list)}")
        md_lines.append("- **Check 2 & 3 — Core Biosynthetic Enzymes & Co-localized Transporters:**")
        for role_k, items in sorted(roles_summary.items()):
            md_lines.append(f"  - **{role_k}** (`n={len(items)}`): " + "; ".join(items[:5]))
        md_lines.append(f"- **Check 1 — Upstream Iron-Box Hits (`<= 4/19` mismatches, `-350..+50 bp`):** `{len(boxes)}` hits")
        for b in sorted(boxes, key=lambda x: x["mismatches"])[:6]:
            md_lines.append(
                f"  - `{b['box_type']}` ({b['identity_pct']}% id, `{b['mismatches']}` mm, offset `{b['rel_offset_bp']}` bp): `{b['matched_seq']}` upstream of **{b['locus_tag']}** (`{b['product']}`)"
            )
        md_lines.append("")

    # Also check NCBI availability for Saccharopolyspora hirsuta (Vanoxonin) & Leptolyngbya (Leptazoline D)
    sh_info = check_ncbi_organism("Saccharopolyspora hirsuta[Organism]")
    lep_info = check_ncbi_organism("Leptolyngbya[Organism] AND complete genome[Title]")
    md_lines.extend([
        "## Producer Genome Availability Check for Remaining Leads",
        f"- ***Saccharopolyspora hirsuta* (`Vanoxonin`):** NCBI nuccore hits = `{sh_info.get('count')}` (IDs: `{sh_info.get('ids')}`)",
        f"- ***Leptolyngbya* (`Leptazoline D`):** NCBI complete genome hits = `{lep_info.get('count')}` (IDs: `{lep_info.get('ids')}`)",
    ])

    pd.DataFrame(all_genes).to_csv(RESULTS_DIR / "genomic_bgc_validation.csv", index=False)
    (RESULTS_DIR / "genomic_bgc_validation.md").write_text("\n".join(md_lines) + "\n")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
