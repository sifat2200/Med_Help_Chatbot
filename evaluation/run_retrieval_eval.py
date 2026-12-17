"""Compare retrieval configurations on a page-level relevance set (qrels).

Examples
  # harness check on the bundled synthetic fixture (BM25 only, no downloads)
  python -m evaluation.run_retrieval_eval

  # your real corpus: first `python store_index.py --dry-run`, then write your own qrels
  python -m evaluation.run_retrieval_eval --corpus data/chunks.jsonl --qrels evaluation/datasets/my_qrels.jsonl --dense

  # compare embedding models and chunk sizes straight from the PDFs (offline, no Pinecone)
  python -m evaluation.run_retrieval_eval --pdf-dir data --qrels my_qrels.jsonl --dense \\
      --embedding-models sentence-transformers/all-MiniLM-L6-v2,BAAI/bge-base-en-v1.5 --chunk-sizes 300:50,800:120

qrels line: {"id": "q1", "query": "...", "relevant": [{"source": "file.pdf", "page": 12}]}
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from evaluation import metrics as M
from evaluation.offline import InMemoryDense, chunks_from_jsonl, load_jsonl
from src.helper import Embedder, chunk_documents, dedupe_chunks, load_pdf, strip_repeated_lines
from src.retrieval import BM25Retriever, Chunk, HybridRetriever

# model-specific prefixes (required for fair evaluation of bge / e5; MiniLM needs none)
PREFIXES = {
    "bge": ("Represent this sentence for searching relevant passages: ", ""),
    "e5": ("query: ", "passage: "),
}


def make_embedder(model: str) -> Embedder:
    for key, (qp, dp) in PREFIXES.items():
        if key in model.lower():
            return Embedder(model, qp, dp)
    return Embedder(model)


DEFAULTS = {
    "corpus": "evaluation/datasets/corpus_fixture.jsonl",
    "qrels": "evaluation/datasets/retrieval_qrels_fixture.jsonl",
}


def page_ids(chunks: list[Chunk]) -> list[tuple]:
    return M.dedupe_keep_order((c.source, c.page) for c in chunks)


def evaluate(retriever: HybridRetriever, qrels: list[dict], k: int) -> dict:
    rows, lat = [], []
    for q in qrels:
        t0 = time.perf_counter()
        res = retriever.retrieve(q["query"])
        lat.append((time.perf_counter() - t0) * 1000)
        retrieved = page_ids(res.chunks)
        rel = {(r["source"], r["page"]) for r in q["relevant"]}
        rows.append({
            "p@k": M.precision_at_k(retrieved, rel, k), "r@k": M.recall_at_k(retrieved, rel, k),
            "mrr": M.reciprocal_rank(retrieved, rel), "ndcg@k": M.ndcg_at_k(retrieved, rel, k),
            "empty": float(not retrieved),
        })
    agg = {name: round(M.mean([r[name] for r in rows]), 4) for name in rows[0]} if rows else {}
    agg["latency"] = M.latency_summary(lat)
    return agg


def build_configs(chunks: list[Chunk], embedder, k: int, use_dense: bool, reranker_name: str) -> dict:
    sparse = BM25Retriever(chunks)
    configs = {
        "bm25 (no threshold)": HybridRetriever(None, sparse, "sparse", k, 12, 0.0, 0.0),
        "bm25 (min_sparse=2.0)": HybridRetriever(None, sparse, "sparse", k, 12, 0.0, 2.0),
    }
    if use_dense and embedder is not None:
        dense = InMemoryDense(chunks, embedder)
        configs["dense (no threshold)"] = HybridRetriever(dense, None, "dense", k, 12, 0.0, 0.0)
        configs["dense (min_dense=0.30)"] = HybridRetriever(dense, None, "dense", k, 12, 0.30, 0.0)
        configs["hybrid RRF (thresholds on)"] = HybridRetriever(dense, sparse, "hybrid", k, 12, 0.30, 2.0)
        if reranker_name:
            from src.retrieval import CrossEncoderReranker

            configs["hybrid + cross-encoder"] = HybridRetriever(dense, sparse, "hybrid", k, 12, 0.30, 2.0,
                                                                CrossEncoderReranker(reranker_name))
    return configs


def to_markdown(title: str, table: dict[str, dict], k: int) -> str:
    lines = [f"### {title}", "", f"| configuration | P@{k} | R@{k} | MRR | nDCG@{k} | empty-result rate | p50 latency (ms) |", "|---|---|---|---|---|---|---|"]
    for name, m in table.items():
        lines.append(f"| {name} | {m['p@k']:.3f} | {m['r@k']:.3f} | {m['mrr']:.3f} | {m['ndcg@k']:.3f} | {m['empty']:.2f} | {m['latency']['p50_ms']} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default=DEFAULTS["corpus"], help="chunks JSONL (ignored with --pdf-dir)")
    ap.add_argument("--pdf-dir", help="build chunks from PDFs instead of a JSONL file")
    ap.add_argument("--qrels", default=DEFAULTS["qrels"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--dense", action="store_true", help="also evaluate dense/hybrid (needs sentence-transformers + model download)")
    ap.add_argument("--embedding-models", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--chunk-sizes", default="800:120", help="comma list of size:overlap (only with --pdf-dir)")
    ap.add_argument("--reranker", default="", help="cross-encoder model name to add a reranked configuration")
    ap.add_argument("--out", default="evaluation/results/retrieval_report")
    args = ap.parse_args(argv)

    qrels = load_jsonl(args.qrels)
    report: dict = {"qrels": args.qrels, "n_queries": len(qrels), "k": args.k, "runs": {}}
    md = [f"# Retrieval evaluation\n\nQueries: {len(qrels)} · k={args.k} · qrels: `{args.qrels}`\n"]

    variants: list[tuple[str, list[Chunk]]] = []
    if args.pdf_dir:
        pages = strip_repeated_lines(load_pdf(args.pdf_dir))
        for spec in args.chunk_sizes.split(","):
            size, overlap = (int(x) for x in spec.split(":"))
            chunks = dedupe_chunks(chunk_documents(pages, size, overlap))
            variants.append((f"chunks {size}/{overlap} (n={len(chunks)})", [Chunk.from_record(c) for c in chunks]))
    else:
        variants.append((f"corpus {Path(args.corpus).name}", chunks_from_jsonl(args.corpus)))

    models = [m.strip() for m in args.embedding_models.split(",") if m.strip()] if args.dense else [""]
    for vname, chunks in variants:
        for model in models:
            embedder = make_embedder(model) if model else None
            label = f"{vname} | embedder={model or 'n/a'}"
            table = {n: evaluate(r, qrels, args.k) for n, r in build_configs(chunks, embedder, args.k, args.dense, args.reranker).items()}
            report["runs"][label] = table
            md.append(to_markdown(label, table, args.k))

    md.append("\n> Page-level relevance. Numbers are only meaningful for the corpus and qrels they were computed on; "
              "the bundled fixture is synthetic and only proves the harness works.\n")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    out.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
