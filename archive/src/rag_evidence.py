"""Local zero-hallucination RAG retriever over project validation docs, CSVs, and SMILES analogs."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from predict import PROJECT_DIR, predict_smiles_list
from retrieve_analogs import AnalogRetriever

RESULTS_DIR = PROJECT_DIR / "results"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

MARKDOWN_SOURCES = [
    RESULTS_DIR / "FINAL_VALIDATION_MATRIX.md",
    RESULTS_DIR / "NOVEL_SIDEROPHORE_SHORTLIST.md",
    RESULTS_DIR / "PAPER_SUMMARY.md",
    PROJECT_DIR / "LIMITATIONS.md",
]

CSV_SOURCES = [
    ("npbdetect", RESULTS_DIR / "npbdetect_novel_candidates.csv"),
    ("novel_candidates", RESULTS_DIR / "novel_siderophore_candidates.csv"),
    ("shortlist", RESULTS_DIR / "novel_siderophore_shortlist.csv"),
    ("mibig", PROCESSED_DIR / "mibig_hard_benchmark.csv"),
    ("siderite_2025", PROCESSED_DIR / "siderite_2025_full_matched.csv"),
]


@dataclass
class EvidenceChunk:
    source: str
    location: str
    text: str


def _chunk_markdown(path: Path) -> list[EvidenceChunk]:
    """Split a markdown file into section-aware chunks with line citations."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    chunks: list[EvidenceChunk] = []
    heading = path.name
    buf: list[str] = []
    start_line = 1

    def flush(end_line: int) -> None:
        text = "\n".join(buf).strip()
        if text:
            chunks.append(
                EvidenceChunk(
                    source=str(path.relative_to(PROJECT_DIR)),
                    location=f"L{start_line}-L{end_line} ({heading})",
                    text=text,
                )
            )

    for idx, line in enumerate(lines, start=1):
        if line.startswith("#"):
            flush(idx - 1)
            heading = line.lstrip("# ").strip()
            buf = [line]
            start_line = idx
        else:
            buf.append(line)
            if len(buf) >= 18 and not line.strip():
                flush(idx)
                buf = []
                start_line = idx + 1
    flush(len(lines))
    return chunks


def _chunk_csv(tag: str, path: Path) -> list[EvidenceChunk]:
    """Convert key CSV rows into searchable text chunks with row citations."""
    if not path.exists():
        return []
    df = pd.read_csv(path)
    if tag == "siderite_2025" and "label" in df.columns:
        df = df[df["label"] == 1]

    chunks: list[EvidenceChunk] = []
    rel = str(path.relative_to(PROJECT_DIR))
    for row_idx, row in df.iterrows():
        parts = []
        for col, val in row.items():
            if col in {"smiles", "raw_smiles", "fast_smiles", "standardized_smiles"}:
                continue
            if pd.notna(val) and str(val).strip() != "":
                parts.append(f"{col}={val}")
        if parts:
            chunks.append(
                EvidenceChunk(
                    source=rel,
                    location=f"row {int(row_idx) + 2}",
                    text=" | ".join(parts),
                )
            )
    return chunks


class EvidenceRAG:
    """Grounded TF-IDF retriever over all local validation artifacts."""

    def __init__(self) -> None:
        self.chunks: list[EvidenceChunk] = []
        for md_path in MARKDOWN_SOURCES:
            self.chunks.extend(_chunk_markdown(md_path))
        for tag, csv_path in CSV_SOURCES:
            self.chunks.extend(_chunk_csv(tag, csv_path))

        if not self.chunks:
            raise RuntimeError("No project evidence files found to index.")

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    def search(self, query: str, top_n: int = 8) -> list[dict]:
        """Return top-n cited evidence chunks matching a natural-language query."""
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).ravel()
        top_idx = np.argsort(-scores)[:top_n]
        results = []
        for idx in top_idx:
            score = float(scores[int(idx)])
            if score <= 0.0:
                continue
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "score": round(score, 4),
                    "source": chunk.source,
                    "location": chunk.location,
                    "text": chunk.text,
                }
            )
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Query local grounded siderophore evidence & structural analogs.")
    parser.add_argument("--query", type=str, help="Natural-language / keyword query over validation docs & CSVs.")
    parser.add_argument("--smiles", type=str, help="Optional SMILES to score and retrieve top-k SIDERITE/MIBiG analogs.")
    parser.add_argument("--top-n", type=int, default=6, help="Number of evidence chunks to retrieve.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of structural analogs per database when --smiles is given.")
    args = parser.parse_args()

    if not args.query and not args.smiles:
        parser.error("Provide --query, --smiles, or both.")

    if args.smiles:
        print("=== ML Prediction + OOD Guardrails ===")
        pred_df = predict_smiles_list([args.smiles], top_k=0)

        retriever = AnalogRetriever()
        analogs = retriever.query(args.smiles, top_k=args.top_k, include_mibig=True)
        sid_hits = [a for a in analogs if a["database"] == "SIDERITE_2025"][: args.top_k]
        if args.top_k > 0:
            if sid_hits:
                pred_df["nearest_siderophore"] = sid_hits[0]["name"]
                pred_df["nearest_siderophore_tc"] = sid_hits[0]["tanimoto"]
                pred_df["nearest_ligand_type"] = sid_hits[0]["ligand_type"]
                pred_df["top_k_analogs"] = "; ".join(
                    f"{h['name']} ({h['ligand_type']}, Tc={h['tanimoto']:.3f})" for h in sid_hits
                )
            else:
                pred_df["nearest_siderophore"] = ""
                pred_df["nearest_siderophore_tc"] = 0.0
                pred_df["nearest_ligand_type"] = ""
                pred_df["top_k_analogs"] = ""
        print(pred_df.to_string(index=False))

        print("\n=== Top Structural Analogs (SIDERITE 2025 + MIBiG 4.0) ===")
        if analogs:
            print(pd.DataFrame(analogs).drop(columns=["query_standardized_smiles"]).to_string(index=False))
        else:
            print("No analogs retrieved (invalid SMILES).")

    if args.query:
        rag = EvidenceRAG()
        hits = rag.search(args.query, top_n=args.top_n)
        print(f"\n=== Grounded Evidence Hits for: {args.query!r} ===")
        if not hits:
            print("No matching evidence found.")
            return
        for i, h in enumerate(hits, start=1):
            snippet = h["text"].replace("\n", " ")
            if len(snippet) > 320:
                snippet = snippet[:317] + "..."
            print(f"[{i}] ({h['score']:.4f}) {h['source']} :: {h['location']}\n    {snippet}")


if __name__ == "__main__":
    main()
