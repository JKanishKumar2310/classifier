"""Run actual EBI HMMER Pfam + NCBI BLASTp (SwissProt) on the 25 extracted BGC proteins."""

import concurrent.futures
import json
from pathlib import Path
import pandas as pd

from run_full_genomic_blastp import hmmer_pfam, ncbi_blastp_swissprot
from validate_bgc_genomics import DATA_DIR, RESULTS_DIR


def load_fasta(path: Path) -> list[dict]:
    items = []
    cur_hdr, cur_seq = None, []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if cur_hdr is not None:
                parts = cur_hdr[1:].split("|", 3)
                items.append({
                    "candidate": parts[0],
                    "locus_tag": parts[1],
                    "role": parts[2],
                    "product": parts[3] if len(parts) > 3 else "",
                    "seq": "".join(cur_seq),
                })
            cur_hdr = line.strip()
            cur_seq = []
        else:
            cur_seq.append(line.strip())
    if cur_hdr is not None:
        parts = cur_hdr[1:].split("|", 3)
        items.append({
            "candidate": parts[0],
            "locus_tag": parts[1],
            "role": parts[2],
            "product": parts[3] if len(parts) > 3 else "",
            "seq": "".join(cur_seq),
        })
    return items


def main() -> None:
    prots = load_fasta(DATA_DIR / "bgc_proteins_key.faa")
    print(f"Loaded {len(prots)} proteins for Pfam HMMER + NCBI SwissProt BLASTp...", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        pfam_res = list(ex.map(lambda p: hmmer_pfam(p["seq"]), prots))

    blast_hits = ncbi_blastp_swissprot([(p["locus_tag"], p["seq"]) for p in prots])

    rows = []
    for p, pfams in zip(prots, pfam_res):
        bh = blast_hits.get(p["locus_tag"], {})
        pfam_str = "; ".join(f"{x['pfam_name']} ({x['pfam_acc']}, E={x['evalue']})" for x in pfams[:3])
        rows.append({
            "candidate": p["candidate"],
            "locus_tag": p["locus_tag"],
            "assigned_role": p["role"],
            "ncbi_product": p["product"],
            "pfam_domains": pfam_str,
            "blastp_swissprot_acc": bh.get("swissprot_acc", ""),
            "blastp_swissprot_hit": bh.get("swissprot_title", ""),
            "blastp_pct_id": bh.get("pct_identity", ""),
            "blastp_evalue": bh.get("evalue", ""),
            "blastp_bitscore": bh.get("bitscore", ""),
        })

    df = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "blastp_domain_verification.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df)} rows)")
    print(df[["candidate", "locus_tag", "assigned_role", "pfam_domains", "blastp_swissprot_acc", "blastp_pct_id", "blastp_evalue", "blastp_swissprot_hit"]].to_string(index=False))


if __name__ == "__main__":
    main()
