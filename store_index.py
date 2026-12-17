"""Build the knowledge base: PDFs -> cleaned, section-aware chunks -> Pinecone (+ local BM25 file).

Differences from the original script
  * source file name, page number and section heading are stored with every vector, so answers can cite them;
  * the original wrote to namespace "medhelp-namespace" but the app queried the default namespace
    (so retrieval found nothing). The namespace now comes from one setting used by both;
  * chunk ids are content-derived, so re-running is idempotent (no duplicates);
  * exact/near-duplicate chunks are removed;
  * a JSONL copy of the chunks is written for keyword (BM25) retrieval and offline evaluation;
  * the embedding dimension is checked against an existing index instead of failing mid-upload.

Usage
  python store_index.py                    # PDFs -> data/chunks.jsonl + data/embeddings.npy (+ Pinecone if the key works)
  python store_index.py --dry-run          # only write data/chunks.jsonl and print statistics
  python store_index.py --reset            # delete the Pinecone namespace first (after changing the embedding model)
  python store_index.py --no-ocr           # skip OCR of scanned PDFs (OCR results are cached in data/ocr_cache/)

The local index (chunks.jsonl + embeddings.npy) is all the chatbot needs; Pinecone is optional.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from src.config import Settings
from src.helper import (chunk_documents, dedupe_chunks, download_hugging_face_embeddings, embedding_text, load_pdf,
                        repair_broken_ligatures, strip_repeated_lines)
from src.retrieval import save_local_embeddings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--dry-run", action="store_true", help="do not contact Pinecone or load the embedding model")
    ap.add_argument("--reset", action="store_true", help="delete existing vectors in the namespace first")
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--no-ocr", action="store_true", help="do not OCR scanned PDFs")
    ap.add_argument("--no-local", action="store_true", help="do not write the local embeddings file")
    ap.add_argument("--no-pinecone", action="store_true", help="never contact Pinecone")
    args = ap.parse_args(argv)

    load_dotenv(override=True)  # .env wins over stale OS-level variables
    s = Settings.from_env()

    pages = load_pdf(args.data_dir, ocr=not args.no_ocr, ocr_lang=s.ocr_langs)
    if not pages:
        print(f"No valid PDF pages found in {args.data_dir}/ - add your medical PDFs there first.")
        return 1
    pages = repair_broken_ligatures(pages)
    pages = strip_repeated_lines(pages)
    chunks = chunk_documents(pages, s.chunk_size, s.chunk_overlap)
    unique = dedupe_chunks(chunks)
    print(f"pages={len(pages)} chunks={len(chunks)} after_dedupe={len(unique)} "
          f"(chunk_size={s.chunk_size}, overlap={s.chunk_overlap})")

    out = Path(s.local_chunks_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for c in unique:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"wrote {out}")
    if args.dry_run:
        return 0

    embedder = download_hugging_face_embeddings(s)
    texts = [embedding_text(c) for c in unique]
    vectors = None
    if not args.no_local or (s.pinecone_api_key and not args.no_pinecone):
        print(f"embedding {len(texts)} chunks with {s.embedding_model} (a few minutes on CPU) ...")
        vectors = embedder.embed_documents(texts)
    if not args.no_local:
        path = save_local_embeddings(out, [c["id"] for c in unique], vectors, s.embedding_model)
        print(f"wrote {path}  (the chatbot searches this file; no Pinecone needed)")

    if args.no_pinecone or not s.pinecone_api_key:
        print("Pinecone skipped (no key or --no-pinecone).")
        return 0
    try:
        return _upload_to_pinecone(s, args, unique, vectors)
    except Exception as exc:  # an invalid/expired key must not undo the local index that was just built
        print(f"Pinecone upload failed ({type(exc).__name__}); the local index is still complete and usable.",
              file=sys.stderr)
        return 0


def _upload_to_pinecone(s, args, unique, vectors) -> int:
    from pinecone import Pinecone, ServerlessSpec

    pc = Pinecone(api_key=s.pinecone_api_key)
    existing = pc.list_indexes().names()
    if s.pinecone_index not in existing:
        pc.create_index(name=s.pinecone_index, dimension=s.embedding_dim, metric="cosine",
                        spec=ServerlessSpec(cloud=s.pinecone_cloud, region=s.pinecone_region))
        print(f"created index {s.pinecone_index} (dim={s.embedding_dim})")
    else:
        dim = pc.describe_index(s.pinecone_index).dimension
        if dim != s.embedding_dim:
            print(f"Index dimension {dim} != EMBEDDING_DIM {s.embedding_dim}. "
                  "Use a new PINECONE_INDEX or fix EMBEDDING_DIM.", file=sys.stderr)
            return 3
    index = pc.Index(s.pinecone_index)
    if args.reset:
        index.delete(delete_all=True, namespace=s.pinecone_namespace)
        print(f"cleared namespace {s.pinecone_namespace}")
    for start in range(0, len(unique), args.batch_size):
        batch = unique[start : start + args.batch_size]
        index.upsert(
            vectors=[
                {
                    "id": c["id"],
                    "values": v,
                    "metadata": {"text": c["text"], **{k: val for k, val in c["metadata"].items() if val not in (None, "")}},
                }
                for c, v in zip(batch, vectors[start : start + args.batch_size])
            ],
            namespace=s.pinecone_namespace,
        )
        print(f"upserted {min(start + args.batch_size, len(unique))}/{len(unique)}")
    print("done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
