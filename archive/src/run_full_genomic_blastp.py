"""Populate SwissProt BLASTp/DIAMOND and antiSMASH Pfam-A verification for BGC target proteins.

Primary workflow reads 7-column tabular output (`qseqid sacc stitle pident evalue bitscore qcovs`)
from `results/blastp_swissprot_raw.tsv` (generated via local DIAMOND `--ultra-sensitive` against
UniProt/SwissProt, PARAM Smriti BLASTp, or NCBI/EBI SwissProt BLASTp), verifies Pfam-A domains for
`LBWT_RS30465` and `LBWT_RS30530` from the Leptazoline D antiSMASH JSON while preserving existing
HMMER Pfam-A annotations, and updates `results/blastp_domain_verification.csv`.

Also exposes `hmmer_pfam` and `ncbi_blastp_swissprot` for compatibility with
`src/run_blastp_validation.py`.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
EXTERNAL_DIR = PROJECT_DIR / "external"

DEFAULT_CSV = RESULTS_DIR / "blastp_domain_verification.csv"
DEFAULT_TSV = RESULTS_DIR / "blastp_swissprot_raw.tsv"
DEFAULT_FASTA = DATA_DIR / "blastp_all_targets.faa"
DEFAULT_DIAMOND_BIN = EXTERNAL_DIR / "swissprot_db" / "diamond"
DEFAULT_DIAMOND_DB = EXTERNAL_DIR / "swissprot_db" / "swissprot"
LEPTAZOLINE_JSON = (
    DATA_DIR
    / "antiSMASH output"
    / "extracted"
    / "leptazoline_d_NZ_AP014640_224000_286000"
    / "leptazoline_d_NZ_AP014640_224000_286000.json"
)

EXPECTED_COLUMNS = [
    "candidate",
    "locus_tag",
    "assigned_role",
    "ncbi_product",
    "pfam_domains",
    "blastp_swissprot_acc",
    "blastp_swissprot_desc",
    "blastp_pct_id",
    "blastp_evalue",
    "blastp_bitscore",
]

EXTRA_LOCI_METADATA = {
    "LBWT_RS30465": {
        "candidate": "Leptazoline D: NRPS+TonB+FecCD (Leptolyngbya)",
        "assigned_role": "CORE_NRPS",
        "fallback_product": "non-ribosomal peptide synthetase",
    },
    "LBWT_RS30530": {
        "candidate": "Leptazoline D: NRPS+TonB+FecCD (Leptolyngbya)",
        "assigned_role": "TRANSPORT_SID_ABC_OR_SIP",
        "fallback_product": "ABC transporter substrate-binding protein",
    },
}


def load_fasta_sequences(fasta_path: Path) -> list[tuple[str, str]]:
    """Load simple `>locus_tag` FASTA sequences as `(locus_tag, sequence)` tuples."""
    records: list[tuple[str, str]] = []
    cur_id: str | None = None
    chunks: list[str] = []
    for raw in fasta_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                records.append((cur_id, "".join(chunks)))
            cur_id = line[1:].split()[0].split("|")[0]
            chunks = []
        else:
            chunks.append(line)
    if cur_id is not None:
        records.append((cur_id, "".join(chunks)))
    return records


def hmmer_pfam(seq: str, timeout: int = 45) -> list[dict[str, str]]:
    """Query EBI HMMER hmmscan against Pfam-A for a single protein sequence."""
    payload = urllib.parse.urlencode({"hmmdb": "pfam", "seq": seq}).encode("utf-8")
    req = urllib.request.Request(
        "https://www.ebi.ac.uk/Tools/hmmer/search/hmmscan",
        data=payload,
        headers={
            "Accept": "application/json",
            "User-Agent": "SiderophoreML-Validator/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))

    hits = data.get("results", {}).get("hits", [])
    parsed: list[dict[str, str]] = []
    for h in hits:
        acc = str(h.get("acc", "")).split(".")[0]
        parsed.append(
            {
                "pfam_name": str(h.get("name", "")),
                "pfam_acc": acc,
                "evalue": str(h.get("evalue", "")),
            }
        )
    return parsed


def clean_swissprot_acc(raw_acc: str) -> str:
    """Normalize UniProt/SwissProt accession strings such as `sp|P0DXD6.1|NAME` -> `P0DXD6`."""
    acc = raw_acc.strip()
    if "|" in acc:
        parts = [p for p in acc.split("|") if p]
        if len(parts) >= 2 and parts[0] in {"sp", "tr", "gb", "ref", "emb", "dbj"}:
            acc = parts[1]
        else:
            acc = parts[0]
    if "." in acc and re.match(r"^[A-Z0-9]{6,10}\.\d+$", acc):
        acc = acc.split(".", 1)[0]
    return acc


def clean_swissprot_desc(raw_title: str) -> str:
    """Format UniProt/NCBI SwissProt `stitle` cleanly without redundant accession prefixes."""
    title = re.sub(r"\s+", " ", raw_title.strip())
    # Strip leading `sp|ACC|ENTRY ` or `gi|...|sp|ACC|ENTRY `
    title = re.sub(r"^(?:gi\|\d+\|)?(?:sp|tr)\|[^|\s]+\|[^\s]+\s+", "", title)
    # Handle NCBI `RecName: Full=...; AltName: ... [Organism]`
    if "RecName:" in title:
        full_m = re.search(r"RecName:\s*Full=([^;]+)", title)
        org_m = re.search(r"(\[[^\]]+\])\s*$", title)
        if full_m:
            desc = full_m.group(1).strip()
            if org_m:
                desc = f"{desc} {org_m.group(1)}"
            return desc
    # Handle UniProt FASTA `Protein name OS=Organism OX=...`
    os_m = re.search(r"\s+OS=(.+?)(?:\s+(?:OX|GN|PE|SV)=|$)", title)
    if os_m:
        protein_part = title[: os_m.start()].strip()
        org_part = os_m.group(1).strip()
        return f"{protein_part} [{org_part}]"
    return title


def format_evalue(val: float) -> str:
    """Format E-value compactly (`0.0` or scientific notation)."""
    if val == 0.0:
        return "0.0"
    if val < 1e-3:
        return f"{val:.2e}"
    return f"{val:.3g}"


def ncbi_blastp_swissprot(
    queries: list[tuple[str, str]],
    evalue: float = 1e-5,
    poll_interval: float = 6.0,
    max_polls: int = 120,
    rid: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Run or fetch an NCBI BLASTp search against the `swissprot` database."""
    if not queries and not rid:
        return {}

    if rid is None:
        qfasta = "\n".join(f">{qid}\n{seq}" for qid, seq in queries)
        payload = urllib.parse.urlencode(
            {
                "CMD": "Put",
                "PROGRAM": "blastp",
                "DATABASE": "swissprot",
                "QUERY": qfasta,
                "EXPECT": str(evalue),
                "HITLIST_SIZE": "1",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "https://blast.ncbi.nlm.nih.gov/Blast.cgi",
            data=payload,
            headers={"User-Agent": "SiderophoreML-Validator/1.0"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            put_html = resp.read().decode("utf-8", errors="replace")
        rid_m = re.search(r"RID = (\S+)", put_html)
        if not rid_m:
            raise RuntimeError("NCBI Blast.cgi did not return a RID")
        rid = rid_m.group(1)

    for _ in range(max_polls):
        with urllib.request.urlopen(
            f"https://blast.ncbi.nlm.nih.gov/Blast.cgi?CMD=Get&FORMAT_OBJECT=SearchInfo&RID={rid}",
            timeout=25,
        ) as resp:
            status_html = resp.read().decode("utf-8", errors="replace")
        if "Status=READY" in status_html:
            break
        if "Status=FAILED" in status_html or "Status=UNKNOWN" in status_html:
            raise RuntimeError(f"NCBI BLAST RID {rid} failed: {status_html[:300]}")
        time.sleep(poll_interval)
    else:
        raise TimeoutError(f"NCBI BLAST RID {rid} timed out after {max_polls} polls")

    with urllib.request.urlopen(
        f"https://blast.ncbi.nlm.nih.gov/Blast.cgi?CMD=Get&FORMAT_TYPE=XML&RID={rid}",
        timeout=45,
    ) as resp:
        xml_txt = resp.read().decode("utf-8", errors="replace")

    results: dict[str, dict[str, Any]] = {}
    root = ET.fromstring(xml_txt)
    for it in root.findall(".//Iteration"):
        qdef = (it.findtext("Iteration_query-def") or "").strip().split()[0]
        qlen = int(it.findtext("Iteration_query-len") or 1)
        hits = it.findall(".//Hit")
        if not hits:
            continue
        top = hits[0]
        hacc = top.findtext("Hit_accession") or ""
        hdef = top.findtext("Hit_def") or ""
        hid = top.findtext("Hit_id") or ""
        hsp = top.find(".//Hsp")
        if hsp is None:
            continue
        ident = int(hsp.findtext("Hsp_identity") or 0)
        alen = int(hsp.findtext("Hsp_align-len") or 1)
        qf = int(hsp.findtext("Hsp_query-from") or 1)
        qt = int(hsp.findtext("Hsp_query-to") or 1)
        ev = float(hsp.findtext("Hsp_evalue") or 1.0)
        bs = float(hsp.findtext("Hsp_bit-score") or 0.0)
        pident = 100.0 * ident / max(alen, 1)
        qcovs = 100.0 * (abs(qt - qf) + 1) / max(qlen, 1)
        acc = clean_swissprot_acc(hacc or hid)
        raw_title = hdef if hdef else hid
        results[qdef] = {
            "swissprot_acc": acc,
            "raw_sacc": hid or hacc,
            "raw_stitle": raw_title,
            "swissprot_title": clean_swissprot_desc(raw_title),
            "pct_identity": round(pident, 2),
            "evalue": ev,
            "bitscore": round(bs, 1),
            "qcovs": round(qcovs, 1),
        }
    return results


def ebi_blastp_swissprot_one(
    qid: str,
    seq: str,
    evalue: float = 1e-5,
    email: str = "researcher@example.org",
    poll_interval: float = 3.0,
    max_polls: int = 40,
) -> dict[str, Any] | None:
    """Query EBI `ncbiblast` against `uniprotkb_swissprot` for one protein and parse JSON."""
    exp_str = "1e-5" if abs(evalue - 1e-5) < 1e-12 else re.sub(r"e([+-])0+(\d+)", r"e\1\2", f"{evalue:g}")
    payload = urllib.parse.urlencode(
        {
            "email": email,
            "program": "blastp",
            "stype": "protein",
            "database": "uniprotkb_swissprot",
            "sequence": seq,
            "exp": exp_str,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "https://www.ebi.ac.uk/Tools/services/rest/ncbiblast/run",
        data=payload,
        headers={"User-Agent": "SiderophoreML-Validator/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        job_id = resp.read().decode("utf-8", errors="replace").strip()

    for _ in range(max_polls):
        with urllib.request.urlopen(
            f"https://www.ebi.ac.uk/Tools/services/rest/ncbiblast/status/{job_id}",
            timeout=15,
        ) as resp:
            status = resp.read().decode("utf-8", errors="replace").strip()
        if status == "FINISHED":
            break
        if status in {"FAILURE", "ERROR", "NOT_FOUND"}:
            raise RuntimeError(f"EBI ncbiblast job {job_id} ({qid}) failed: {status}")
        time.sleep(poll_interval)
    else:
        raise TimeoutError(f"EBI ncbiblast job {job_id} ({qid}) timed out")

    with urllib.request.urlopen(
        f"https://www.ebi.ac.uk/Tools/services/rest/ncbiblast/result/{job_id}/json",
        timeout=25,
    ) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))

    hits = data.get("hits", [])
    if not hits:
        return None
    top = hits[0]
    hsps = top.get("hit_hsps", [])
    if not hsps:
        return None
    hsp = hsps[0]
    qlen = max(len(seq), 1)
    qf = int(hsp.get("hsp_query_from") or 1)
    qt = int(hsp.get("hsp_query_to") or 1)
    qcovs = 100.0 * (abs(qt - qf) + 1) / qlen
    raw_def = str(top.get("hit_def") or top.get("hit_desc") or "")
    # Strip leading `SP:ACC ID ` if present in EBI hit_def
    raw_def_clean = re.sub(r"^(?:SP|TR):\S+\s+\S+\s+", "", raw_def).strip()
    acc = clean_swissprot_acc(str(top.get("hit_acc") or ""))
    return {
        "swissprot_acc": acc,
        "raw_sacc": f"sp|{acc}|{top.get('hit_id', acc)}",
        "raw_stitle": raw_def_clean or raw_def,
        "swissprot_title": clean_swissprot_desc(raw_def_clean or raw_def),
        "pct_identity": round(float(hsp.get("hsp_identity") or 0.0), 2),
        "evalue": float(hsp.get("hsp_expect") or 1.0),
        "bitscore": round(float(hsp.get("hsp_bit_score") or 0.0), 1),
        "qcovs": round(qcovs, 1),
    }


def ebi_blastp_swissprot(
    queries: list[tuple[str, str]],
    evalue: float = 1e-5,
    max_workers: int = 4,
    stagger_sec: float = 0.5,
) -> dict[str, dict[str, Any]]:
    """Run polite concurrent EBI `ncbiblast` queries against `uniprotkb_swissprot`."""
    import concurrent.futures

    results: dict[str, dict[str, Any]] = {}

    def _run_one(idx: int, qid: str, seq: str) -> tuple[str, dict[str, Any] | None]:
        time.sleep((idx % max_workers) * stagger_sec)
        hit = ebi_blastp_swissprot_one(qid, seq, evalue=evalue, poll_interval=2.0, max_polls=60)
        return qid, hit

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_one, idx, qid, seq) for idx, (qid, seq) in enumerate(queries)]
        for done_n, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            qid, hit = fut.result()
            if hit is not None:
                results[qid] = hit
            print(f"  [{done_n}/{len(queries)}] {qid} -> {hit['swissprot_acc'] if hit else 'NO_HIT'}", flush=True)

    # Preserve input query order
    return {qid: results[qid] for qid, _ in queries if qid in results}


def write_blastp_raw_tsv(hits: dict[str, dict[str, Any]], tsv_path: Path) -> None:
    """Write 7-column tabular BLASTp output matching `outfmt 6 qseqid sacc stitle pident evalue bitscore qcovs`."""
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    with tsv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        for qid, hit in hits.items():
            writer.writerow(
                [
                    qid,
                    hit.get("raw_sacc") or hit["swissprot_acc"],
                    hit.get("raw_stitle") or hit["swissprot_title"],
                    f"{hit['pct_identity']:.2f}",
                    format_evalue(float(hit["evalue"])),
                    f"{hit['bitscore']:.1f}",
                    f"{hit.get('qcovs', 0.0):.1f}",
                ]
            )


def parse_blastp_tsv(tsv_path: Path) -> dict[str, dict[str, Any]]:
    """Parse 7-column BLASTp TSV and keep the best hit per `qseqid`."""
    best: dict[str, dict[str, Any]] = {}
    with tsv_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\n\r")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 6:
                continue
            qseqid = parts[0].strip().split()[0]
            sacc = parts[1].strip()
            stitle = parts[2].strip()
            pident = float(parts[3])
            ev = float(parts[4])
            bitscore = float(parts[5])
            qcovs = float(parts[6]) if len(parts) >= 7 and parts[6].strip() else 0.0

            prev = best.get(qseqid)
            if prev is None or (ev < prev["evalue"]) or (ev == prev["evalue"] and bitscore > prev["bitscore"]):
                best[qseqid] = {
                    "swissprot_acc": clean_swissprot_acc(sacc),
                    "swissprot_title": clean_swissprot_desc(stitle),
                    "pct_identity": round(pident, 2),
                    "evalue": ev,
                    "bitscore": round(bitscore, 1),
                    "qcovs": round(qcovs, 1),
                }
    return best


def extract_antismash_annotations(json_path: Path, target_loci: set[str]) -> dict[str, dict[str, str]]:
    """Extract NCBI product and Pfam-A domain annotations from an antiSMASH JSON file."""
    if not json_path.exists():
        return {}
    data = json.loads(json_path.read_text(encoding="utf-8"))
    products: dict[str, str] = {}
    pfams: dict[str, list[tuple[float, str, str]]] = {lt: [] for lt in target_loci}

    for rec in data.get("records", []):
        for feat in rec.get("features", []):
            quals = feat.get("qualifiers", {})
            lt_list = quals.get("locus_tag", [])
            if not lt_list:
                continue
            lt = lt_list[0]
            if lt not in target_loci:
                continue
            ftype = feat.get("type", "")
            if ftype == "CDS":
                prod = quals.get("product", [""])[0]
                if prod:
                    products[lt] = prod
            elif ftype == "PFAM_domain":
                name = quals.get("aSDomain", [""])[0]
                acc = quals.get("db_xref", [""])[0].split(".")[0]
                ev_str = quals.get("evalue", ["1.0"])[0]
                try:
                    ev = float(ev_str)
                except ValueError:
                    ev = 1.0
                if name and acc:
                    pfams[lt].append((ev, name, acc))

    out: dict[str, dict[str, str]] = {}
    for lt in target_loci:
        seen: set[str] = set()
        dom_parts: list[str] = []
        for ev, name, acc in sorted(pfams.get(lt, []), key=lambda x: x[0]):
            if acc in seen:
                continue
            seen.add(acc)
            dom_parts.append(f"{name} ({acc}, E={ev:.1e})")
        out[lt] = {
            "ncbi_product": products.get(lt, ""),
            "pfam_domains": "; ".join(dom_parts),
        }
    return out


def update_verification_csv(
    csv_path: Path,
    blast_hits: dict[str, dict[str, Any]],
    antismash_json: Path = LEPTAZOLINE_JSON,
    target_loci_order: list[str] | None = None,
) -> pd.DataFrame:
    """Update `blastp_domain_verification.csv` cleanly without clobbering existing Pfam-A data."""
    df = pd.read_csv(csv_path, dtype=str).fillna("")

    if "blastp_swissprot_hit" in df.columns and "blastp_swissprot_desc" not in df.columns:
        df = df.rename(columns={"blastp_swissprot_hit": "blastp_swissprot_desc"})
    elif "blastp_swissprot_hit" in df.columns and "blastp_swissprot_desc" in df.columns:
        mask = df["blastp_swissprot_desc"].str.strip() == ""
        df.loc[mask, "blastp_swissprot_desc"] = df.loc[mask, "blastp_swissprot_hit"]
        df = df.drop(columns=["blastp_swissprot_hit"])

    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    existing_loci = set(df["locus_tag"].str.strip())
    missing_extra = [lt for lt in EXTRA_LOCI_METADATA if lt not in existing_loci]
    if missing_extra:
        as_annots = extract_antismash_annotations(antismash_json, set(missing_extra))
        extra_rows = []
        for lt in missing_extra:
            meta = EXTRA_LOCI_METADATA[lt]
            ann = as_annots.get(lt, {})
            extra_rows.append(
                {
                    "candidate": meta["candidate"],
                    "locus_tag": lt,
                    "assigned_role": meta["assigned_role"],
                    "ncbi_product": ann.get("ncbi_product") or meta["fallback_product"],
                    "pfam_domains": ann.get("pfam_domains", ""),
                    "blastp_swissprot_acc": "",
                    "blastp_swissprot_desc": "",
                    "blastp_pct_id": "",
                    "blastp_evalue": "",
                    "blastp_bitscore": "",
                }
            )
        df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)

    # Order rows consistently so Leptazoline D proteins stay grouped together
    if target_loci_order:
        rank = {lt: idx for idx, lt in enumerate(target_loci_order)}
        # Group by candidate order of first appearance, then locus_tag / target order inside candidate
        cand_order = {c: i for i, c in enumerate(dict.fromkeys(df["candidate"]))}
        df["_cand_rank"] = df["candidate"].map(cand_order)
        df["_lt_rank"] = df["locus_tag"].map(lambda x: rank.get(x, 10_000))
        df = df.sort_values(["_cand_rank", "_lt_rank", "locus_tag"], kind="stable").drop(
            columns=["_cand_rank", "_lt_rank"]
        )

    for idx, row in df.iterrows():
        lt = str(row["locus_tag"]).strip()
        bh = blast_hits.get(lt)
        if not bh:
            df.at[idx, "blastp_swissprot_acc"] = "NO_HIT"
            df.at[idx, "blastp_swissprot_desc"] = "No SwissProt hit (E <= 1e-5)"
            df.at[idx, "blastp_pct_id"] = ""
            df.at[idx, "blastp_evalue"] = ""
            df.at[idx, "blastp_bitscore"] = ""
            continue
        df.at[idx, "blastp_swissprot_acc"] = bh["swissprot_acc"]
        df.at[idx, "blastp_swissprot_desc"] = bh["swissprot_title"]
        df.at[idx, "blastp_pct_id"] = f"{float(bh['pct_identity']):.2f}"
        df.at[idx, "blastp_evalue"] = format_evalue(float(bh["evalue"]))
        df.at[idx, "blastp_bitscore"] = f"{float(bh['bitscore']):.1f}"

    df = df[EXPECTED_COLUMNS].reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    return df


def diamond_blastp_swissprot(
    fasta_path: Path,
    tsv_path: Path,
    diamond_bin: Path = DEFAULT_DIAMOND_BIN,
    diamond_db: Path = DEFAULT_DIAMOND_DB,
    evalue: float = 1e-5,
) -> dict[str, dict[str, Any]]:
    """Run local DIAMOND blastp (`--ultra-sensitive`) against SwissProt and parse top hits."""
    if not diamond_bin.exists():
        raise FileNotFoundError(f"DIAMOND binary not found at {diamond_bin}")
    dmnd_file = diamond_db if str(diamond_db).endswith(".dmnd") else Path(f"{diamond_db}.dmnd")
    if not dmnd_file.exists():
        raise FileNotFoundError(f"DIAMOND SwissProt DB not found at {dmnd_file}")
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(diamond_bin),
        "blastp",
        "-q",
        str(fasta_path),
        "-d",
        str(diamond_db),
        "-o",
        str(tsv_path),
        "--ultra-sensitive",
        "-e",
        str(evalue),
        "--max-target-seqs",
        "5",
        "--outfmt",
        "6",
        "qseqid",
        "sseqid",
        "stitle",
        "pident",
        "evalue",
        "bitscore",
        "qcovhsp",
    ]
    subprocess.run(cmd, check=True)
    return parse_blastp_tsv(tsv_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Populate SwissProt BLASTp/DIAMOND verification CSV.")
    parser.add_argument("--tsv", type=Path, default=DEFAULT_TSV, help="Path to 7-column BLASTp/DIAMOND raw TSV.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to blastp_domain_verification.csv.")
    parser.add_argument("--fasta", type=Path, default=DEFAULT_FASTA, help="Target protein FASTA.")
    parser.add_argument("--diamond-bin", type=Path, default=DEFAULT_DIAMOND_BIN, help="Path to local diamond binary.")
    parser.add_argument("--diamond-db", type=Path, default=DEFAULT_DIAMOND_DB, help="Path prefix to diamond SwissProt DB.")
    parser.add_argument("--run-diamond", action="store_true", help="Run local DIAMOND --ultra-sensitive against SwissProt.")
    parser.add_argument("--ncbi-rid", type=str, default=None, help="Fetch SwissProt results from an NCBI RID if TSV is absent.")
    parser.add_argument("--fetch-ncbi", action="store_true", help="Submit FASTA to NCBI SwissProt BLASTp if TSV is absent.")
    parser.add_argument("--fetch-ebi", action="store_true", help="Run polite sequential EBI ncbiblast (uniprotkb_swissprot) if TSV is absent.")
    args = parser.parse_args()

    target_order = [lt for lt, _ in load_fasta_sequences(args.fasta)] if args.fasta.exists() else None

    if args.run_diamond:
        blast_hits = diamond_blastp_swissprot(
            args.fasta, args.tsv, diamond_bin=args.diamond_bin, diamond_db=args.diamond_db
        )
    elif args.tsv.exists():
        blast_hits = parse_blastp_tsv(args.tsv)
    elif args.ncbi_rid or args.fetch_ncbi:
        queries = load_fasta_sequences(args.fasta)
        blast_hits = ncbi_blastp_swissprot(queries, rid=args.ncbi_rid)
        write_blastp_raw_tsv(blast_hits, args.tsv)
    elif args.fetch_ebi:
        queries = load_fasta_sequences(args.fasta)
        blast_hits = ebi_blastp_swissprot(queries)
        write_blastp_raw_tsv(blast_hits, args.tsv)
    else:
        raise FileNotFoundError(
            f"{args.tsv} not found. Run with --run-diamond, copy blastp_results.tsv from PARAM Smriti, or pass --fetch-ebi / --fetch-ncbi / --ncbi-rid."
        )

    df = update_verification_csv(args.csv, blast_hits, target_loci_order=target_order)
    hit_count = int((df["blastp_swissprot_acc"] != "NO_HIT").sum())
    print(f"Updated {args.csv}: {len(df)} rows ({hit_count}/{len(df)} with SwissProt hits <= 1e-5).")


if __name__ == "__main__":
    main()
