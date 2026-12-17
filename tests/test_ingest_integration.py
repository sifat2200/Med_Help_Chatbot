"""Ingestion integration: real PDF -> pages with metadata -> chunks -> JSONL -> BM25 retrieval with citation metadata."""
import json

import store_index
from src.helper import load_pdf
from src.retrieval import BM25Retriever


def make_pdf(path, pages: list[str]) -> None:
    """Write a minimal but valid multi-page PDF (Helvetica text) so pypdf can extract it."""
    objs: list[bytes] = []
    n_pages = len(pages)
    kids = " ".join(f"{3 + i * 2} 0 R" for i in range(n_pages))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    font_id = 3 + n_pages * 2
    for i, text in enumerate(pages):
        content = "BT /F1 12 Tf 50 700 Td " + " ".join(f"({line}) Tj 0 -16 Td" for line in text.split("\n")) + " ET"
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + i * 2} 0 R "
                    f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode())
        objs.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream".encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))


PAGE1 = "Hypertension means persistently high blood pressure.\nIt often has no symptoms and is found by measurement.\nManagement includes reducing salt and regular exercise."
PAGE2 = "Antibiotics treat bacterial infections.\nThey do not work against viruses such as the common cold.\nMisuse contributes to antibiotic resistance."


def test_load_pdf_keeps_source_and_page(tmp_path):
    make_pdf(tmp_path / "guide.pdf", [PAGE1, PAGE2])
    (tmp_path / "evil.pdf").write_bytes(b"MZ not a pdf")
    pages = load_pdf(tmp_path)
    assert [(p["metadata"]["source"], p["metadata"]["page"]) for p in pages] == [("guide.pdf", 1), ("guide.pdf", 2)]
    assert "high blood pressure" in pages[0]["text"]


def test_store_index_dry_run_writes_chunks_and_bm25_cites_correct_page(tmp_path, monkeypatch):
    make_pdf(tmp_path / "guide.pdf", [PAGE1, PAGE2])
    out = tmp_path / "chunks.jsonl"
    monkeypatch.setenv("LOCAL_CHUNKS_PATH", str(out))
    monkeypatch.setenv("PINECONE_API_KEY", "")
    assert store_index.main(["--data-dir", str(tmp_path), "--dry-run"]) == 0
    recs = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert recs and all(r["metadata"]["source"] == "guide.pdf" for r in recs)
    hits = BM25Retriever.from_jsonl(out).search("do antibiotics work against viruses", 2)
    assert hits[0].source == "guide.pdf" and hits[0].page == 2


def test_store_index_without_pdfs_exits_cleanly(tmp_path):
    assert store_index.main(["--data-dir", str(tmp_path), "--dry-run"]) == 1
