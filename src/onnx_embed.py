"""Query embeddings without PyTorch.

``sentence-transformers`` pulls in PyTorch, which costs ~0.9 GB of RAM in the server process. On an 8 GB machine that
memory is what the Llama model needs, and the whole app slows to a crawl. The same MiniLM weights exported to ONNX
run in ONNX Runtime with ~0.1 GB and produce the same vectors, so the stored embeddings stay valid.

Export once (needs torch, which stays installed for ingestion):  python -m src.onnx_embed
"""
from __future__ import annotations

import json
import sys
from collections import OrderedDict
from pathlib import Path

DEFAULT_DIR = "model/embedder-onnx"
MAX_LEN = 256


class OnnxEmbedder:
    """Same interface as ``helper.Embedder`` (``embed_query`` / ``embed_documents``)."""

    def __init__(self, model_dir: str | Path, model_name: str = "", query_prefix: str = "", doc_prefix: str = "",
                 cache_size: int = 512, threads: int = 2):
        self.model_dir = Path(model_dir)
        self.model_name = model_name
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix
        self.threads = threads
        self._session = None
        self._tok = None
        self._names: list[str] = []
        self._cache: "OrderedDict[str, list[float]]" = OrderedDict()
        self._cache_size = cache_size
        self.cache_hits = 0

    @staticmethod
    def available(model_dir: str | Path, model_name: str = "") -> bool:
        d = Path(model_dir)
        if not ((d / "model.onnx").is_file() and (d / "tokenizer.json").is_file()):
            return False
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return not model_name or meta.get("model") == model_name

    def _load(self) -> None:
        if self._session is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False  # keep the memory footprint small
        self._session = ort.InferenceSession(str(self.model_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self._names = [i.name for i in self._session.get_inputs()]
        self._tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self._tok.enable_truncation(max_length=MAX_LEN)
        self._tok.enable_padding()

    def _encode(self, texts: list[str]):
        import numpy as np

        self._load()
        enc = self._tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype="int64")
        mask = np.array([e.attention_mask for e in enc], dtype="int64")
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self._names:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self._session.run(None, feed)[0]                      # (batch, seq, dim)
        m = mask[..., None].astype("float32")
        pooled = (hidden * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-9)   # mean pooling over real tokens
        pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
        return pooled

    def embed_query(self, text: str) -> list[float]:
        key = text.strip()
        if key in self._cache:
            self._cache.move_to_end(key)
            self.cache_hits += 1
            return self._cache[key]
        vec = self._encode([self.query_prefix + key])[0].tolist()
        self._cache[key] = vec
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return vec

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            out.extend(self._encode([self.doc_prefix + t for t in texts[i:i + batch_size]]).tolist())
        return out


def export(model_name: str = "sentence-transformers/all-MiniLM-L6-v2", out_dir: str | Path = DEFAULT_DIR) -> Path:
    """Export a sentence-transformers model to ONNX and verify it reproduces the original vectors."""
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    st = SentenceTransformer(model_name)
    bert = st[0].auto_model.eval()
    st.tokenizer.save_pretrained(str(out))  # writes tokenizer.json (fast tokenizer)
    dummy = st.tokenizer(["export example", "another example sentence"], padding=True, return_tensors="pt")
    args = (dummy["input_ids"], dummy["attention_mask"], dummy.get("token_type_ids", torch.zeros_like(dummy["input_ids"])))
    kwargs = dict(input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["last_hidden_state"],
                  dynamic_axes={n: {0: "batch", 1: "seq"} for n in ["input_ids", "attention_mask", "token_type_ids", "last_hidden_state"]},
                  opset_version=14)
    with torch.no_grad():
        try:
            torch.onnx.export(bert, args, str(out / "model.onnx"), dynamo=False, **kwargs)
        except TypeError:  # older torch has no ``dynamo`` argument
            torch.onnx.export(bert, args, str(out / "model.onnx"), **kwargs)
    (out / "meta.json").write_text(json.dumps({"model": model_name}), encoding="utf-8")

    sample = ["What is the treatment for typhoid fever?", "Antibiotic resistance is a growing threat.", "Paracetamol 500 mg tablets"]
    ref = st.encode(sample, normalize_embeddings=True)
    got = np.array(OnnxEmbedder(out, model_name).embed_documents(sample))
    worst = float((ref * got).sum(axis=1).min())
    print(f"exported to {out}; worst cosine vs sentence-transformers = {worst:.6f}")
    if worst < 0.999:
        raise SystemExit("ONNX vectors differ from the original model; do not use them")
    return out


if __name__ == "__main__":
    export(*(sys.argv[1:3]))
