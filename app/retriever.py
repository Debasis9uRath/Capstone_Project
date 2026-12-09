from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize as sk_normalize

from app.triage import _build_model_inputs, load_triage_model

try:
    from rank_bm25 import BM25Okapi
except Exception:  # pragma: no cover
    BM25Okapi = None

try:
    from sentence_transformers import CrossEncoder, SentenceTransformer
except Exception:  # pragma: no cover
    CrossEncoder = None
    SentenceTransformer = None

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:  # pragma: no cover
    RecursiveCharacterTextSplitter = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
CHROMA_DIR = PROJECT_ROOT / "chroma_store"
REPORT_PATH = PROJECT_ROOT / "reports" / "partD_support_assistant.md"

DEFAULT_HELP_CENTER_PATH = DATA_DIR / "help_center.json"
DEFAULT_GOLDEN_SET_PATH = DATA_DIR / "golden_set.json"
DEFAULT_OOS_SET_PATH = DATA_DIR / "oos_questions.json"
RAG_ANSWER_PROMPT_PATH = PROMPTS_DIR / "rag_answer.txt"

OOS_REFUSAL_TEXT = "I don't have information about that. Please contact support."
DEFAULT_GUARDRAIL_THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

DEFAULT_EMBEDDING_MODEL = os.environ.get(
    "EMBEDDING_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2"
)
DEFAULT_CROSS_ENCODER_MODEL = os.environ.get(
    "CROSS_ENCODER_MODEL_ID", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
DEFAULT_COLLECTION_NAME = os.environ.get("CHROMA_COLLECTION_NAME", "help_center_policies")

DEFAULT_RAG_ANSWER_PROMPT = (
    "Role:\n"
    "You are a policy assistant for a food-delivery customer support platform.\n\n"
    "Instruction:\n"
    "Answer only using the context below. If the answer is not in the context, say you do not know.\n\n"
    "Context:\n"
    "{context}\n\n"
    "Question:\n"
    "{question}\n\n"
    "Answer:"
)

_EMBEDDER_CACHE: dict[str, Any] = {}
_CROSS_ENCODER_CACHE: dict[str, Any] = {}
_BEST_RETRIEVER_CACHE: dict[str, Any] = {}


def tokenize_alnum(text: str) -> list[str]:
    """Split on anything other than letters and digits (e.g., ZPOL-GC-04 -> ['zpol', 'gc', '04'])."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def parse_policy_category(doc_id: str) -> str:
    """Extract the two letters immediately following 'ZPOL-' (e.g., ZPOL-GC-04 -> 'GC')."""
    match = re.search(r"ZPOL-([A-Za-z]{2})(?:-|$)", str(doc_id).strip())
    if not match:
        raise ValueError(f"Could not extract two-letter ZPOL category from doc_id: {doc_id!r}")
    return match.group(1).upper()


def load_help_center_docs(help_center_path: Path | None = None) -> list[dict[str, str]]:
    """Load help_center.json and format each entry as '<doc_id>: <text>' with ZPOL category metadata."""
    path = help_center_path or DEFAULT_HELP_CENTER_PATH
    if not path.exists():
        raise FileNotFoundError(f"Missing help center corpus: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    records: list[tuple[str, str]] = []

    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            doc_id = str(item.get("doc_id") or item.get("id") or "").strip()
            text = str(item.get("text") or item.get("content") or item.get("body") or "").strip()
            if doc_id and text:
                records.append((doc_id, text))
    elif isinstance(raw, dict):
        for key, val in raw.items():
            if isinstance(val, dict):
                doc_id = str(val.get("doc_id") or val.get("id") or key).strip()
                text = str(val.get("text") or val.get("content") or val.get("body") or "").strip()
            else:
                doc_id = str(key).strip()
                text = str(val).strip()
            if doc_id and text:
                records.append((doc_id, text))
    else:
        raise ValueError("Unsupported structure in help_center.json")

    docs: list[dict[str, str]] = []
    for doc_id, text in records:
        category = parse_policy_category(doc_id)
        indexed_text = f"{doc_id}: {text}"
        docs.append(
            {
                "doc_id": doc_id,
                "policy_text": text,
                "indexed_text": indexed_text,
                "category": category,
            }
        )
    return docs


def compute_corpus_lengths(docs: list[dict[str, str]]) -> dict[str, int]:
    """Compute max character lengths for raw policy text and indexed '<doc_id>: <text>' strings."""
    assert len(docs) > 0, "Expected non-empty help center corpus."
    max_text_len = max(len(d["policy_text"]) for d in docs)
    max_indexed_len = max(len(d["indexed_text"]) for d in docs)
    return {
        "n_docs": len(docs),
        "max_policy_text_chars": max_text_len,
        "max_indexed_text_chars": max_indexed_len,
    }


def _fallback_recursive_split(text: str, chunk_size: int = 300, chunk_overlap: int = 0) -> list[str]:
    """Fallback recursive character splitter if langchain_text_splitters is unavailable."""
    if len(text) <= chunk_size:
        return [text]
    seps = ["\n\n", "\n", ". ", " ", ""]
    step = max(1, chunk_size - chunk_overlap)
    for sep in seps:
        if sep == "":
            return [text[i : i + chunk_size] for i in range(0, len(text), step)]
        parts = text.split(sep)
        if len(parts) > 1:
            chunks: list[str] = []
            current = ""
            for p in parts:
                candidate = f"{current}{sep}{p}" if current else p
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = p
            if current:
                chunks.append(current)
            if all(len(c) <= chunk_size for c in chunks):
                return chunks
    return [text[i : i + chunk_size] for i in range(0, len(text), step)]


def verify_single_chunk_splitting(
    docs: list[dict[str, str]],
    chunk_size: int = 300,
    chunk_overlap: int = 0,
) -> dict[str, Any]:
    """Verify recursive character splitting at chunk_size=300 yields 1 chunk per document."""
    if RecursiveCharacterTextSplitter is not None:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        split_fn = splitter.split_text
    else:
        split_fn = lambda txt: _fallback_recursive_split(txt, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    raw_chunks_per_doc = [len(split_fn(d["policy_text"])) for d in docs]
    indexed_chunks_per_doc = [len(split_fn(d["indexed_text"])) for d in docs]

    assert all(c == 1 for c in raw_chunks_per_doc), (
        f"Expected every raw policy doc to remain 1 chunk at size={chunk_size}, got {raw_chunks_per_doc}"
    )
    assert all(c == 1 for c in indexed_chunks_per_doc), (
        f"Expected every indexed doc to remain 1 chunk at size={chunk_size}, got {indexed_chunks_per_doc}"
    )

    return {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "raw_total_chunks": sum(raw_chunks_per_doc),
        "indexed_total_chunks": sum(indexed_chunks_per_doc),
        "all_single_chunk": True,
    }


class LocalEmbeddingBackend:
    """Unified embedding backend supporting SentenceTransformer (normalized) or TF-IDF cosine stand-in."""

    def __init__(self, model_name: str | None = None, force_tfidf: bool = False) -> None:
        env_tfidf = os.environ.get("USE_TFIDF_STANDIN", "").strip().lower() in {"1", "true", "yes"}
        self.use_tfidf = force_tfidf or env_tfidf or (SentenceTransformer is None)
        self.requested_model = (model_name or DEFAULT_EMBEDDING_MODEL).strip()

        if not self.use_tfidf:
            assert SentenceTransformer is not None
            self.model = SentenceTransformer(self.requested_model)
            self.backend_label = f"SentenceTransformer({self.requested_model}, normalize_embeddings=True)"
        else:
            self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            self._fitted = False
            self.backend_label = "TfidfVectorizer(ngram_range=(1, 2)) + L2-normalized cosine stand-in"

    def fit_corpus(self, corpus_texts: list[str]) -> None:
        if self.use_tfidf:
            self.vectorizer.fit(corpus_texts)
            self._fitted = True

    def encode_normalized(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        if not self.use_tfidf:
            emb = self.model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            arr = np.asarray(emb, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.clip(norms, a_min=1e-12, a_max=None)
        else:
            assert self._fitted, "TF-IDF stand-in must be fitted on corpus texts before encoding."
            mat = self.vectorizer.transform(texts).toarray().astype(np.float32)
            arr = sk_normalize(mat, norm="l2", axis=1).astype(np.float32)

        assert arr.ndim == 2 and arr.shape[0] == len(texts) and arr.shape[1] > 0, (
            f"Invalid embedding matrix shape: {arr.shape}"
        )
        norms_1d = np.linalg.norm(arr, axis=1)
        max_dev = float(np.max(np.abs(norms_1d - 1.0)))
        assert max_dev <= 1e-6, f"Embedding unit-length check failed: max |norm - 1| = {max_dev:.2e}"
        return arr


def get_embedding_backend(
    model_name: str | None = None,
    corpus_texts: list[str] | None = None,
) -> LocalEmbeddingBackend:
    """Return a cached embedding backend so documents and queries use the exact same model."""
    cache_key = model_name or DEFAULT_EMBEDDING_MODEL
    if cache_key not in _EMBEDDER_CACHE:
        try:
            _EMBEDDER_CACHE[cache_key] = LocalEmbeddingBackend(model_name=cache_key, force_tfidf=False)
        except Exception:
            _EMBEDDER_CACHE[cache_key] = LocalEmbeddingBackend(model_name=cache_key, force_tfidf=True)

    backend = _EMBEDDER_CACHE[cache_key]
    if corpus_texts is not None and backend.use_tfidf and not backend._fitted:
        backend.fit_corpus(corpus_texts)
    return backend


def get_or_create_cosine_collection(
    persist_dir: Path | None = None,
    collection_name: str | None = None,
    reset: bool = False,
) -> Any:
    """Create or load a persisted ChromaDB collection explicitly configured with cosine HNSW distance."""
    store_path = persist_dir or CHROMA_DIR
    store_path.mkdir(parents=True, exist_ok=True)
    name = collection_name or DEFAULT_COLLECTION_NAME

    client = chromadb.PersistentClient(path=str(store_path))
    if reset:
        try:
            client.delete_collection(name=name)
        except Exception:
            pass

    try:
        collection = client.get_or_create_collection(
            name=name,
            configuration={"hnsw": {"space": "cosine"}},
        )
    except TypeError:
        collection = client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
    return collection


def query_cosine_collection(
    collection: Any,
    query_embedding: list[float],
    n_results: int = 5,
    where: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Query a cosine-space Chroma collection and convert distance to similarity via (1 - distance)."""
    kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        kwargs["where"] = where

    res = collection.query(**kwargs)
    ids_list = (res.get("ids") or [[]])[0]
    docs_list = (res.get("documents") or [[]])[0]
    metas_list = (res.get("metadatas") or [[]])[0]
    dists_list = (res.get("distances") or [[]])[0]

    hits: list[dict[str, Any]] = []
    for doc_id, doc_str, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
        d_val = float(dist)
        sim_val = 1.0 - d_val
        hits.append(
            {
                "doc_id": doc_id,
                "document": doc_str,
                "metadata": meta or {},
                "distance": d_val,
                "similarity": sim_val,
            }
        )
    return hits


def _upsert_report_section(report_path: Path, marker_prefix: str, section_body: str) -> None:
    start_marker = f"<!-- {marker_prefix}_START -->"
    end_marker = f"<!-- {marker_prefix}_END -->"
    wrapped = f"{start_marker}\n{section_body.strip()}\n{end_marker}"

    report_path.parent.mkdir(parents=True, exist_ok=True)
    if not report_path.exists():
        report_path.write_text(f"# Part D — Support Assistant Evaluation Report\n\n{wrapped}\n", encoding="utf-8")
        return

    existing = report_path.read_text(encoding="utf-8")
    if start_marker in existing and end_marker in existing:
        before = existing.split(start_marker, 1)[0]
        after = existing.split(end_marker, 1)[1]
        updated = f"{before}{wrapped}{after}"
    else:
        sep = "" if existing.endswith("\n\n") else ("\n" if existing.endswith("\n") else "\n\n")
        updated = f"{existing}{sep}{wrapped}\n"
    report_path.write_text(updated, encoding="utf-8")


def _format_task2_report_section(
    lengths: dict[str, int],
    split_check: dict[str, Any],
    vector_dim: int,
    backend_label: str,
    collection_name: str,
    persist_dir: Path,
    collection_count: int,
    category_filter: str,
    query_text: str,
    filtered_results: list[dict[str, Any]],
) -> str:
    max_text_len = lengths["max_policy_text_chars"]
    max_idx_len = lengths["max_indexed_text_chars"]
    total_chunks = split_check["raw_total_chunks"]
    n_docs = lengths["n_docs"]

    lines = [
        "## Task 2 — Retrieval Index & Persisted Cosine Store",
        "",
        f"- **Corpus & Format:** Built from `data/help_center.json` (`{n_docs}` policies) with each entry indexed as `\"<doc_id>: <text>\"` and metadata `{{\"category\": <two letters after ZPOL->}}` so exact policy codes remain searchable.",
        f"- **Embedding Model & Unit-Norm Check:** `{backend_label}` used identically for both documents and queries; embedding dimension = `{vector_dim}`, with every vector verified to have unit L2 norm within `1e-6`.",
        f"- **Document Lengths:** Longest policy text alone = `{max_text_len}` characters; longest indexed string (`\"<doc_id>: <text>\"`) = `{max_idx_len}` characters.",
        f"- **Chunking Check (`chunk_size=300`):** Recursive character splitting at `chunk_size=300` yields `{total_chunks}` total chunks across `{n_docs}` documents (`1` chunk per policy for both raw text and `\"<doc_id>: <text>\"`). Because each policy entry is already concise and self-contained (such as a single rule, window, or eligibility condition), splitting it into smaller chunks would sever policy IDs or split single rules across boundaries without adding retrieval precision.",
        f"- **Chroma Cosine Collection:** Persisted in `{persist_dir}` (collection `{collection_name}`) with HNSW `space=\"cosine\"`. Cosine similarity is computed as `1 - distance` (note: Chroma's default is squared Euclidean distance, where unit-length vectors would use `1 - distance / 2`).",
        f"- **Collection Count:** `{collection_count}`",
        "",
        f"### Metadata-Filtered Query Example (`category == \"{category_filter}\"`)",
        "",
        f"- **Query:** `{query_text}`",
        f"- **Filter:** `{{\"category\": \"{category_filter}\"}}`",
        "",
        "| Rank | Doc ID | Category | Distance | Similarity (`1 - dist`) | Indexed Document |",
        "|---:|:---|:---|---:|---:|:---|",
    ]

    if not filtered_results:
        lines.append("| - | - | - | - | - | No matching documents returned |")
    else:
        for rank, item in enumerate(filtered_results, start=1):
            cat = str(item["metadata"].get("category", ""))
            doc_esc = str(item["document"]).replace("|", "\\|")
            lines.append(
                f"| {rank} | `{item['doc_id']}` | `{cat}` | {item['distance']:.4f} | "
                f"{item['similarity']:.4f} | {doc_esc} |"
            )

    return "\n".join(lines)


def build_and_persist_index(
    help_center_path: Path | None = None,
    persist_dir: Path | None = None,
    collection_name: str | None = None,
    embedding_model_name: str | None = None,
    report_path: Path | None = None,
    sample_category_filter: str = "RF",
    sample_query_text: str = "What is the status of my refund and how long does it take?",
    top_k: int = 3,
) -> dict[str, Any]:
    """Build persisted cosine Chroma index from help_center.json, run a metadata-filtered query, and update report."""
    docs = load_help_center_docs(help_center_path)
    lengths = compute_corpus_lengths(docs)
    split_check = verify_single_chunk_splitting(docs, chunk_size=300, chunk_overlap=0)

    indexed_texts = [d["indexed_text"] for d in docs]
    doc_ids = [d["doc_id"] for d in docs]
    metadatas = [{"category": d["category"], "doc_id": d["doc_id"]} for d in docs]

    embedder = get_embedding_backend(model_name=embedding_model_name, corpus_texts=indexed_texts)
    doc_embeddings = embedder.encode_normalized(indexed_texts)
    vector_dim = int(doc_embeddings.shape[1])

    collection = get_or_create_cosine_collection(
        persist_dir=persist_dir,
        collection_name=collection_name,
        reset=True,
    )
    collection.add(
        ids=doc_ids,
        documents=indexed_texts,
        embeddings=doc_embeddings.tolist(),
        metadatas=metadatas,
    )
    collection_count = int(collection.count())
    assert collection_count == len(docs), (
        f"Expected collection count {len(docs)}, got {collection_count}"
    )

    query_vec = embedder.encode_normalized([sample_query_text])[0].tolist()
    filtered_results = query_cosine_collection(
        collection=collection,
        query_embedding=query_vec,
        n_results=top_k,
        where={"category": sample_category_filter.upper()},
    )

    section_md = _format_task2_report_section(
        lengths=lengths,
        split_check=split_check,
        vector_dim=vector_dim,
        backend_label=embedder.backend_label,
        collection_name=collection.name,
        persist_dir=persist_dir or CHROMA_DIR,
        collection_count=collection_count,
        category_filter=sample_category_filter.upper(),
        query_text=sample_query_text,
        filtered_results=filtered_results,
    )
    target_report = report_path or REPORT_PATH
    _upsert_report_section(target_report, "PARTD_TASK2", section_md)

    print(
        f"Part D Task 2 complete | docs={collection_count} | dim={vector_dim} | "
        f"max_text={lengths['max_policy_text_chars']} | max_indexed={lengths['max_indexed_text_chars']} | "
        f"single_chunk_300={split_check['all_single_chunk']} | store={persist_dir or CHROMA_DIR}"
    )
    return {
        "lengths": lengths,
        "split_check": split_check,
        "vector_dim": vector_dim,
        "backend_label": embedder.backend_label,
        "collection_count": collection_count,
        "filtered_results": filtered_results,
        "report_path": str(target_report),
    }


class BM25Retriever:
    """BM25 keyword retriever (TF, IDF, length normalization) returning only positive-score docs."""

    def __init__(self, docs: list[dict[str, str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.doc_ids = [d["doc_id"] for d in docs]
        self.doc_map = {d["doc_id"]: d for d in docs}
        self.tokenized_corpus = [tokenize_alnum(d["indexed_text"]) for d in docs]
        self.k1 = k1
        self.b = b
        self._use_lib = BM25Okapi is not None

        if self._use_lib:
            assert BM25Okapi is not None
            self._bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)
        else:
            self.n_docs = len(self.tokenized_corpus)
            self.doc_lens = [len(toks) for toks in self.tokenized_corpus]
            self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs > 0 else 1.0
            df: dict[str, int] = {}
            for toks in self.tokenized_corpus:
                for tok in set(toks):
                    df[tok] = df.get(tok, 0) + 1
            self.idf: dict[str, float] = {
                tok: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
                for tok, freq in df.items()
            }

    def rank(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        q_tokens = tokenize_alnum(query)
        if not q_tokens:
            return []

        if self._use_lib:
            raw_scores = self._bm25.get_scores(q_tokens)
            scored: list[tuple[str, float]] = []
            for doc_id, score in zip(self.doc_ids, raw_scores):
                s_val = float(score)
                if s_val > 0.0:
                    scored.append((doc_id, s_val))
        else:
            scored = []
            for doc_id, toks, dl in zip(self.doc_ids, self.tokenized_corpus, self.doc_lens):
                if not toks:
                    continue
                tf_map: dict[str, int] = {}
                for t in toks:
                    tf_map[t] = tf_map.get(t, 0) + 1
                norm_len = 1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-12))
                score_sum = 0.0
                for qt in q_tokens:
                    tf = tf_map.get(qt, 0)
                    if tf > 0:
                        idf_w = self.idf.get(qt, 0.0)
                        denom = tf + self.k1 * norm_len
                        score_sum += idf_w * ((tf * (self.k1 + 1.0)) / max(denom, 1e-12))
                if score_sum > 0.0:
                    scored.append((doc_id, float(score_sum)))

        scored.sort(key=lambda item: (-item[1], item[0]))
        out: list[dict[str, Any]] = []
        for doc_id, s_val in scored[:top_k]:
            d = self.doc_map[doc_id]
            out.append(
                {
                    "doc_id": doc_id,
                    "document": d["indexed_text"],
                    "metadata": {"category": d["category"], "doc_id": doc_id},
                    "score": s_val,
                }
            )
        return out


def load_golden_questions(golden_path: Path | None = None) -> list[dict[str, str]]:
    """Load the 16 golden evaluation questions from data/golden_set.json."""
    path = golden_path or DEFAULT_GOLDEN_SET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Missing golden evaluation set: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("questions") if isinstance(raw, dict) and "questions" in raw else raw
    assert isinstance(items, list), "Expected golden_set.json to contain a list of question items."

    questions: list[dict[str, str]] = []
    for idx, item in enumerate(items, start=1):
        assert isinstance(item, dict), f"Golden item {idx} is not a dict."
        qid = str(item.get("qid") or item.get("id") or f"Q{idx:02d}").strip()
        qtext = str(
            item.get("question")
            or item.get("query")
            or item.get("text")
            or ""
        ).strip()
        expected_id = str(
            item.get("expected_doc_id")
            or item.get("doc_id")
            or item.get("target_doc_id")
            or ""
        ).strip()
        assert qtext and expected_id, f"Golden item {idx} missing question text or expected_doc_id: {item}"
        questions.append({"qid": qid, "question": qtext, "expected_doc_id": expected_id})

    assert len(questions) == 16, f"Expected 16 golden questions, got {len(questions)}."
    return questions


def retrieve_dense_top_k(
    query: str,
    collection: Any,
    embedder: LocalEmbeddingBackend,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """(a) Dense retrieval by cosine similarity using the same normalized embedding model."""
    q_vec = embedder.encode_normalized([query])[0].tolist()
    hits = query_cosine_collection(collection=collection, query_embedding=q_vec, n_results=top_k)
    for h in hits:
        h["score"] = h["similarity"]
    return hits


def fuse_reciprocal_rank(
    dense_hits: list[dict[str, Any]],
    bm25_hits: list[dict[str, Any]],
    docs_by_id: dict[str, dict[str, str]],
    k: int = 60,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """(c) Fuse dense and BM25 rankings (top 10 each) via RRF: 1/(k + rank_dense) + 1/(k + rank_bm25)."""
    rrf_scores: dict[str, float] = {}
    for rank_idx, item in enumerate(dense_hits[:10], start=1):
        did = item["doc_id"]
        rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (k + rank_idx)

    for rank_idx, item in enumerate(bm25_hits[:10], start=1):
        did = item["doc_id"]
        rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (k + rank_idx)

    ordered_ids = sorted(rrf_scores.keys(), key=lambda did: (-rrf_scores[did], did))[:top_n]
    fused: list[dict[str, Any]] = []
    for did in ordered_ids:
        d = docs_by_id[did]
        fused.append(
            {
                "doc_id": did,
                "document": d["indexed_text"],
                "metadata": {"category": d["category"], "doc_id": did},
                "score": float(rrf_scores[did]),
            }
        )
    return fused


def get_cross_encoder(model_name: str | None = None) -> tuple[Any | None, str]:
    """Attempt to load a local CrossEncoder model; return (None, reason) if unavailable."""
    if os.environ.get("DISABLE_CROSS_ENCODER", "").strip().lower() in {"1", "true", "yes"}:
        return None, "disabled via DISABLE_CROSS_ENCODER"
    if CrossEncoder is None:
        return None, "sentence_transformers.CrossEncoder unavailable"

    resolved = (model_name or DEFAULT_CROSS_ENCODER_MODEL).strip()
    if resolved in _CROSS_ENCODER_CACHE:
        cached = _CROSS_ENCODER_CACHE[resolved]
        return cached, f"CrossEncoder({resolved})"
    try:
        assert CrossEncoder is not None
        ce = CrossEncoder(resolved)
        _CROSS_ENCODER_CACHE[resolved] = ce
        return ce, f"CrossEncoder({resolved})"
    except Exception as exc:
        return None, f"fallback_identical_to_hybrid ({exc})"


def rerank_hybrid_with_cross_encoder(
    query: str,
    hybrid_hits: list[dict[str, Any]],
    cross_encoder: Any | None,
) -> list[dict[str, Any]]:
    """(d) Re-order hybrid top 10 with a cross-encoder; if unavailable, preserve hybrid order."""
    if not hybrid_hits:
        return []
    if cross_encoder is None:
        return [dict(h) for h in hybrid_hits]

    pairs = [[query, h["document"]] for h in hybrid_hits]
    ce_scores = cross_encoder.predict(pairs, show_progress_bar=False)
    rescored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, (h, s) in enumerate(zip(hybrid_hits, ce_scores)):
        updated = dict(h)
        updated["score"] = float(s)
        rescored.append((float(s), idx, updated))

    rescored.sort(key=lambda tup: (-tup[0], tup[1]))
    return [item[2] for item in rescored]


def _find_rank(hits: list[dict[str, Any]], expected_doc_id: str, max_rank: int = 10) -> int | None:
    """Return 1-based rank of expected_doc_id within top max_rank hits, or None if absent."""
    target = expected_doc_id.strip()
    for idx, h in enumerate(hits[:max_rank], start=1):
        if str(h.get("doc_id", "")).strip() == target:
            return idx
    return None


def _compute_hit_at_k_and_mrr(ranks: list[int | None], k: int = 3) -> dict[str, float]:
    n = len(ranks)
    assert n > 0
    hit_rate = sum(1 for r in ranks if r is not None and r <= k) / n
    mrr = sum((1.0 / r) if r is not None else 0.0 for r in ranks) / n
    return {"hit_at_3": hit_rate, "mrr": mrr}


def _build_failure_analyses(
    per_question_rows: list[dict[str, Any]],
    questions: list[dict[str, str]],
    docs_by_id: dict[str, dict[str, str]],
) -> list[str]:
    """Generate at least two failure analyses for ranks outside top 3 (or lowest-ranked if none)."""
    retriever_keys = ["dense", "bm25", "hybrid", "reranked"]
    retriever_labels = {
        "dense": "(a) Dense Cosine",
        "bm25": "(b) BM25 Keyword",
        "hybrid": "(c) Hybrid RRF (k=60)",
        "reranked": "(d) Cross-Encoder Re-ranked",
    }
    q_lookup = {q["qid"]: q for q in questions}

    outside_top3: list[tuple[int, str, str, dict[str, Any]]] = []
    fallback_candidates: list[tuple[int, str, str, dict[str, Any]]] = []

    for row in per_question_rows:
        qid = row["qid"]
        for rkey in retriever_keys:
            r_val = row["ranks"][rkey]
            numeric_rank = r_val if r_val is not None else 999
            entry = (numeric_rank, qid, rkey, row)
            fallback_candidates.append(entry)
            if r_val is None or r_val > 3:
                outside_top3.append(entry)

    outside_top3.sort(key=lambda t: (-t[0], t[1], t[2]))
    fallback_candidates.sort(key=lambda t: (-t[0], t[1], t[2]))

    selected = outside_top3[:2] if len(outside_top3) >= 2 else fallback_candidates[:2]
    analyses: list[str] = []

    for num_rank, qid, rkey, row in selected:
        q_info = q_lookup[qid]
        exp_id = q_info["expected_doc_id"]
        exp_doc_text = docs_by_id.get(exp_id, {}).get("indexed_text", exp_id)
        q_tokens = set(tokenize_alnum(q_info["question"]))
        doc_tokens = set(tokenize_alnum(exp_doc_text))
        overlap = sorted(q_tokens & doc_tokens)

        rank_display = "miss" if row["ranks"][rkey] is None else str(row["ranks"][rkey])
        fixing_retrievers = [
            retriever_labels[k]
            for k in retriever_keys
            if row["ranks"][k] is not None and row["ranks"][k] <= 3
        ]

        has_code_or_id = bool(re.search(r"\bzpol\b|\b[a-z]{2,4}-\d+\b", q_info["question"].lower()))
        if rkey == "bm25" and (len(overlap) <= 1 or has_code_or_id):
            cause_type = "missing exact term / lexical token overlap"
        else:
            cause_type = "vocabulary mismatch between query phrasing and policy wording"

        if fixing_retrievers:
            fix_clause = (
                f"Improved into top 3 by {', '.join(fixing_retrievers)} "
                f"(ranks: dense={row['ranks_str']['dense']}, bm25={row['ranks_str']['bm25']}, "
                f"hybrid={row['ranks_str']['hybrid']}, reranked={row['ranks_str']['reranked']})."
            )
            remedy_clause = ""
        else:
            fix_clause = (
                "No retriever placed the expected policy in the top 3 on this question "
                f"(ranks: dense={row['ranks_str']['dense']}, bm25={row['ranks_str']['bm25']}, "
                f"hybrid={row['ranks_str']['hybrid']}, reranked={row['ranks_str']['reranked']})."
            )
            remedy_clause = (
                " A targeted query rewrite or explicit policy-code/synonym alias map (expanding customer "
                "phrasing to canonical ZPOL terms and policy identifiers) would bridge the gap."
            )

        analyses.append(
            f"- **{qid} on {retriever_labels[rkey]} (rank: `{rank_display}`, expected `{exp_id}`):** "
            f"The primary cause is a **{cause_type}** between the question (\"{q_info['question']}\") "
            f"and `{exp_doc_text}` (shared alphanumeric tokens: `{overlap}`). {fix_clause}{remedy_clause}"
        )

    return analyses


def evaluate_four_retrievers_on_golden_set(
    help_center_path: Path | None = None,
    golden_path: Path | None = None,
    persist_dir: Path | None = None,
    collection_name: str | None = None,
    embedding_model_name: str | None = None,
    cross_encoder_model_name: str | None = None,
    report_path: Path | None = None,
    rrf_k: int = 60,
) -> dict[str, Any]:
    """Run (a) Dense, (b) BM25, (c) Hybrid RRF, and (d) Cross-Encoder over the 16 golden questions."""
    docs = load_help_center_docs(help_center_path)
    docs_by_id = {d["doc_id"]: d for d in docs}
    indexed_texts = [d["indexed_text"] for d in docs]

    embedder = get_embedding_backend(model_name=embedding_model_name, corpus_texts=indexed_texts)
    collection = get_or_create_cosine_collection(
        persist_dir=persist_dir,
        collection_name=collection_name,
        reset=False,
    )
    if int(collection.count()) != len(docs):
        doc_embeddings = embedder.encode_normalized(indexed_texts)
        collection = get_or_create_cosine_collection(
            persist_dir=persist_dir,
            collection_name=collection_name,
            reset=True,
        )
        collection.add(
            ids=[d["doc_id"] for d in docs],
            documents=indexed_texts,
            embeddings=doc_embeddings.tolist(),
            metadatas=[{"category": d["category"], "doc_id": d["doc_id"]} for d in docs],
        )

    bm25 = BM25Retriever(docs=docs, k1=1.5, b=0.75)
    cross_encoder, ce_label = get_cross_encoder(cross_encoder_model_name)
    questions = load_golden_questions(golden_path)

    keys = ["dense", "bm25", "hybrid", "reranked"]
    ranks_by_ret: dict[str, list[int | None]] = {k: [] for k in keys}
    per_question_rows: list[dict[str, Any]] = []

    for q_item in questions:
        q_text = q_item["question"]
        exp_id = q_item["expected_doc_id"]

        dense_top10 = retrieve_dense_top_k(q_text, collection=collection, embedder=embedder, top_k=10)
        bm25_top10 = bm25.rank(q_text, top_k=10)
        hybrid_top10 = fuse_reciprocal_rank(
            dense_hits=dense_top10,
            bm25_hits=bm25_top10,
            docs_by_id=docs_by_id,
            k=rrf_k,
            top_n=10,
        )
        reranked_top10 = rerank_hybrid_with_cross_encoder(
            query=q_text,
            hybrid_hits=hybrid_top10,
            cross_encoder=cross_encoder,
        )

        q_ranks = {
            "dense": _find_rank(dense_top10, exp_id, max_rank=10),
            "bm25": _find_rank(bm25_top10, exp_id, max_rank=10),
            "hybrid": _find_rank(hybrid_top10, exp_id, max_rank=10),
            "reranked": _find_rank(reranked_top10, exp_id, max_rank=10),
        }
        q_ranks_str = {
            rk: ("miss" if rv is None else str(rv))
            for rk, rv in q_ranks.items()
        }
        for rk in keys:
            ranks_by_ret[rk].append(q_ranks[rk])

        per_question_rows.append(
            {
                "qid": q_item["qid"],
                "question": q_text,
                "expected_doc_id": exp_id,
                "ranks": q_ranks,
                "ranks_str": q_ranks_str,
            }
        )

    metrics_by_ret = {
        rk: _compute_hit_at_k_and_mrr(ranks_by_ret[rk], k=3)
        for rk in keys
    }
    analyses = _build_failure_analyses(
        per_question_rows=per_question_rows,
        questions=questions,
        docs_by_id=docs_by_id,
    )

    table_lines = [
        "| # | QID | Expected Doc | (a) Dense Cosine | (b) BM25 Keyword | (c) Hybrid RRF (k=60) | (d) Cross-Encoder Re-ranked |",
        "|---:|:---|:---|---:|---:|---:|---:|",
    ]
    for idx, r in enumerate(per_question_rows, start=1):
        exp_esc = r["expected_doc_id"].replace("|", "\\|")
        table_lines.append(
            f"| {idx} | `{r['qid']}` | `{exp_esc}` | "
            f"{r['ranks_str']['dense']} | {r['ranks_str']['bm25']} | "
            f"{r['ranks_str']['hybrid']} | {r['ranks_str']['reranked']} |"
        )

    metrics_lines = [
        "| Retriever | Hit Rate @ 3 | Mean Reciprocal Rank (MRR) |",
        "|:---|---:|---:|",
        f"| (a) Dense Cosine | {metrics_by_ret['dense']['hit_at_3']:.4f} | {metrics_by_ret['dense']['mrr']:.4f} |",
        f"| (b) BM25 Keyword (`re.findall(r'[a-z0-9]+', text.lower())`, score > 0) | {metrics_by_ret['bm25']['hit_at_3']:.4f} | {metrics_by_ret['bm25']['mrr']:.4f} |",
        f"| (c) Hybrid RRF (`k={rrf_k}`, top 10 each) | {metrics_by_ret['hybrid']['hit_at_3']:.4f} | {metrics_by_ret['hybrid']['mrr']:.4f} |",
        f"| (d) Cross-Encoder Re-ranked (`{ce_label}`) | {metrics_by_ret['reranked']['hit_at_3']:.4f} | {metrics_by_ret['reranked']['mrr']:.4f} |",
    ]

    section_md = "\n".join(
        [
            "## Task 3 — Retrieval Strategies & Measurement (16 Golden Questions)",
            "",
            "### Rank by Question (`1`–`10`, or `miss` if outside Top 10)",
            "",
            *table_lines,
            "",
            "### Hit Rate @ 3 and Mean Reciprocal Rank (MRR)",
            "",
            *metrics_lines,
            "",
            "### Failure Analyses",
            "",
            *analyses,
        ]
    )

    target_report = report_path or REPORT_PATH
    _upsert_report_section(target_report, "PARTD_TASK3", section_md)

    print(
        "Part D Task 3 complete | "
        f"Dense(H@3={metrics_by_ret['dense']['hit_at_3']:.4f}, MRR={metrics_by_ret['dense']['mrr']:.4f}) | "
        f"BM25(H@3={metrics_by_ret['bm25']['hit_at_3']:.4f}, MRR={metrics_by_ret['bm25']['mrr']:.4f}) | "
        f"Hybrid(H@3={metrics_by_ret['hybrid']['hit_at_3']:.4f}, MRR={metrics_by_ret['hybrid']['mrr']:.4f}) | "
        f"Rerank(H@3={metrics_by_ret['reranked']['hit_at_3']:.4f}, MRR={metrics_by_ret['reranked']['mrr']:.4f})"
    )
    return {
        "rows": per_question_rows,
        "metrics": metrics_by_ret,
        "cross_encoder": ce_label,
        "failure_analyses": analyses,
        "report_path": str(target_report),
    }


def load_rag_answer_prompt(prompt_path: Path | None = None) -> str:
    """Load prompts/rag_answer.txt (or fallback default if not yet written)."""
    path = prompt_path or RAG_ANSWER_PROMPT_PATH
    if path.exists():
        return path.read_text(encoding="utf-8")
    return DEFAULT_RAG_ANSWER_PROMPT


def _select_best_retriever_key(metrics_by_ret: dict[str, dict[str, float]]) -> str:
    """Select best retriever by MRR, then Hit@3, then preference order reranked > hybrid > dense > bm25."""
    preference = {"reranked": 4, "hybrid": 3, "dense": 2, "bm25": 1}
    return max(
        metrics_by_ret.keys(),
        key=lambda k: (
            metrics_by_ret[k].get("mrr", 0.0),
            metrics_by_ret[k].get("hit_at_3", 0.0),
            preference.get(k, 0),
        ),
    )


def _retrieve_with_strategy(
    question: str,
    strategy_key: str,
    *,
    docs: list[dict[str, str]],
    docs_by_id: dict[str, dict[str, str]],
    collection: Any,
    embedder: LocalEmbeddingBackend,
    bm25: BM25Retriever,
    cross_encoder: Any | None,
    rrf_k: int = 60,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve top_k documents for a question using the chosen Task 3 strategy."""
    dense_top10 = retrieve_dense_top_k(question, collection=collection, embedder=embedder, top_k=10)
    if strategy_key == "dense":
        return dense_top10[:top_k]

    bm25_top10 = bm25.rank(question, top_k=10)
    if strategy_key == "bm25":
        return bm25_top10[:top_k]

    hybrid_top10 = fuse_reciprocal_rank(
        dense_hits=dense_top10,
        bm25_hits=bm25_top10,
        docs_by_id=docs_by_id,
        k=rrf_k,
        top_n=10,
    )
    if strategy_key == "hybrid":
        return hybrid_top10[:top_k]

    reranked_top10 = rerank_hybrid_with_cross_encoder(
        query=question,
        hybrid_hits=hybrid_top10,
        cross_encoder=cross_encoder,
    )
    return reranked_top10[:top_k]


def _resolve_best_retriever_bundle(
    help_center_path: Path | None = None,
    golden_path: Path | None = None,
    persist_dir: Path | None = None,
    collection_name: str | None = None,
    embedding_model_name: str | None = None,
    cross_encoder_model_name: str | None = None,
    rrf_k: int = 60,
) -> dict[str, Any]:
    """Build or reuse retrieval components and select the best retriever from Task 3."""
    cache_key = str(persist_dir or CHROMA_DIR)
    if cache_key in _BEST_RETRIEVER_CACHE:
        return _BEST_RETRIEVER_CACHE[cache_key]

    docs = load_help_center_docs(help_center_path)
    docs_by_id = {d["doc_id"]: d for d in docs}
    indexed_texts = [d["indexed_text"] for d in docs]

    embedder = get_embedding_backend(model_name=embedding_model_name, corpus_texts=indexed_texts)
    collection = get_or_create_cosine_collection(
        persist_dir=persist_dir,
        collection_name=collection_name,
        reset=False,
    )
    if int(collection.count()) != len(docs):
        doc_embeddings = embedder.encode_normalized(indexed_texts)
        collection = get_or_create_cosine_collection(
            persist_dir=persist_dir,
            collection_name=collection_name,
            reset=True,
        )
        collection.add(
            ids=[d["doc_id"] for d in docs],
            documents=indexed_texts,
            embeddings=doc_embeddings.tolist(),
            metadatas=[{"category": d["category"], "doc_id": d["doc_id"]} for d in docs],
        )

    bm25 = BM25Retriever(docs=docs, k1=1.5, b=0.75)
    cross_encoder, ce_label = get_cross_encoder(cross_encoder_model_name)

    best_key = "hybrid"
    best_metrics: dict[str, float] = {}
    try:
        eval_out = evaluate_four_retrievers_on_golden_set(
            help_center_path=help_center_path,
            golden_path=golden_path,
            persist_dir=persist_dir,
            collection_name=collection_name,
            embedding_model_name=embedding_model_name,
            cross_encoder_model_name=cross_encoder_model_name,
            rrf_k=rrf_k,
        )
        metrics_map = eval_out.get("metrics") or {}
        if metrics_map:
            best_key = _select_best_retriever_key(metrics_map)
            best_metrics = metrics_map[best_key]
    except FileNotFoundError:
        best_key = "dense"

    bundle = {
        "best_key": best_key,
        "best_metrics": best_metrics,
        "cross_encoder_label": ce_label,
        "docs": docs,
        "docs_by_id": docs_by_id,
        "collection": collection,
        "embedder": embedder,
        "bm25": bm25,
        "cross_encoder": cross_encoder,
    }
    _BEST_RETRIEVER_CACHE[cache_key] = bundle
    return bundle


def load_oos_questions(oos_path: Path | None = None) -> list[dict[str, str]]:
    """Load the 8 out-of-scope questions from data/oos_questions.json."""
    path = oos_path or DEFAULT_OOS_SET_PATH
    if not path.exists():
        raise FileNotFoundError(f"Missing out-of-scope question set: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.get("questions") if isinstance(raw, dict) and "questions" in raw else raw
    assert isinstance(items, list), "Expected oos_questions.json to contain a list."

    out: list[dict[str, str]] = []
    for idx, item in enumerate(items, start=1):
        assert isinstance(item, dict), f"OOS item {idx} must be a dict."
        qid = str(item.get("qid") or item.get("id") or f"OOS-{idx:02d}").strip()
        domain = str(item.get("domain") or "unspecified").strip()
        qtext = str(item.get("question") or item.get("query") or item.get("text") or "").strip()
        assert qtext, f"OOS item {idx} missing question text: {item}"
        out.append({"qid": qid, "domain": domain, "question": qtext})

    assert len(out) == 8, f"Expected 8 out-of-scope questions, got {len(out)}."
    return out


def get_top_dense_cosine_similarity(
    question: str,
    collection: Any,
    embedder: LocalEmbeddingBackend,
) -> float:
    """Compute top dense cosine similarity (1 - distance from cosine Chroma collection)."""
    top_hits = retrieve_dense_top_k(question, collection=collection, embedder=embedder, top_k=1)
    if not top_hits:
        return 0.0
    return float(1.0 - float(top_hits[0]["distance"]))


def answer(
    question: str,
    *,
    top_k: int = 3,
    similarity_threshold: float | None = 0.35,
    strategy_override: str | None = None,
    prompt_path: Path | None = None,
    model_name: str | None = None,
    max_new_tokens: int = 160,
) -> dict[str, Any]:
    """Retrieve with the best Task 3 retriever, enforce cosine similarity guardrail, and generate."""
    cleaned_q = str(question).strip()
    assert cleaned_q, "Question must be a non-empty string."

    bundle = _resolve_best_retriever_bundle()
    top_dense_sim = get_top_dense_cosine_similarity(
        cleaned_q,
        collection=bundle["collection"],
        embedder=bundle["embedder"],
    )

    if similarity_threshold is not None and top_dense_sim < float(similarity_threshold):
        return {
            "question": cleaned_q,
            "answer": OOS_REFUSAL_TEXT,
            "refused": True,
            "top_dense_similarity": top_dense_sim,
            "similarity_threshold": float(similarity_threshold),
            "retriever_used": "guardrail_refusal",
            "backend": "none (guardrail short-circuit)",
            "context": "",
            "retrieved_docs": [],
            "prompt": "",
        }

    chosen_strategy = strategy_override or bundle["best_key"]
    retrieved_hits = _retrieve_with_strategy(
        cleaned_q,
        chosen_strategy,
        docs=bundle["docs"],
        docs_by_id=bundle["docs_by_id"],
        collection=bundle["collection"],
        embedder=bundle["embedder"],
        bm25=bundle["bm25"],
        cross_encoder=bundle["cross_encoder"],
        top_k=top_k,
    )

    context_str = (
        "\n".join(f"- {h['document']}" for h in retrieved_hits)
        if retrieved_hits
        else "No relevant policy context found."
    )
    template = load_rag_answer_prompt(prompt_path)
    formatted_prompt = (
        template.replace("{context}", context_str).replace("{question}", cleaned_q)
    )

    use_stub = os.environ.get("USE_STUB_LLM", "").strip().lower() in {"1", "true", "yes"}
    if use_stub:
        top_doc_text = retrieved_hits[0]["document"] if retrieved_hits else "I do not know."
        answer_text = top_doc_text
        backend_used = "deterministic_stub (top retrieved policy text)"
    else:
        model, tokenizer, device = load_triage_model(model_name)
        model_inputs = _build_model_inputs(formatted_prompt, tokenizer, device)
        input_ids = model_inputs.get("input_ids")
        input_len = int(input_ids.shape[1]) if input_ids is not None and input_ids.ndim >= 2 else 0

        with torch.no_grad():
            generated_ids = model.generate(
                **model_inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated_ids[:, input_len:] if input_len > 0 else generated_ids
        answer_text = tokenizer.decode(new_tokens[0], skip_special_tokens=True).strip()
        backend_used = model_name or os.environ.get("TRIAGE_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")

    return {
        "question": cleaned_q,
        "answer": answer_text,
        "refused": False,
        "top_dense_similarity": top_dense_sim,
        "similarity_threshold": float(similarity_threshold) if similarity_threshold is not None else None,
        "retriever_used": chosen_strategy,
        "backend": backend_used,
        "context": context_str,
        "retrieved_docs": retrieved_hits,
        "prompt": formatted_prompt,
    }


def evaluate_guardrail_threshold_sweep(
    thresholds: list[float] | None = None,
    golden_path: Path | None = None,
    oos_path: Path | None = None,
    help_center_path: Path | None = None,
    persist_dir: Path | None = None,
    collection_name: str | None = None,
    embedding_model_name: str | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Sweep cosine similarity threshold over golden (16) and OOS (8) questions and update report."""
    sweep_values = sorted(thresholds or DEFAULT_GUARDRAIL_THRESHOLDS)
    bundle = _resolve_best_retriever_bundle(
        help_center_path=help_center_path,
        golden_path=golden_path,
        persist_dir=persist_dir,
        collection_name=collection_name,
        embedding_model_name=embedding_model_name,
    )
    golden_qs = load_golden_questions(golden_path)
    oos_qs = load_oos_questions(oos_path)

    golden_sims = [
        {
            "qid": q["qid"],
            "question": q["question"],
            "top_sim": get_top_dense_cosine_similarity(
                q["question"], collection=bundle["collection"], embedder=bundle["embedder"]
            ),
        }
        for q in golden_qs
    ]
    oos_sims = [
        {
            "qid": q["qid"],
            "domain": q["domain"],
            "question": q["question"],
            "top_sim": get_top_dense_cosine_similarity(
                q["question"], collection=bundle["collection"], embedder=bundle["embedder"]
            ),
        }
        for q in oos_qs
    ]

    sweep_rows: list[dict[str, Any]] = []
    for tau in sweep_values:
        golden_answered = sum(1 for item in golden_sims if item["top_sim"] >= tau)
        oos_refused = sum(1 for item in oos_sims if item["top_sim"] < tau)
        golden_share = golden_answered / len(golden_sims)
        oos_share = oos_refused / len(oos_sims)
        combined_rate = (golden_answered + oos_refused) / (len(golden_sims) + len(oos_sims))
        sweep_rows.append(
            {
                "threshold": float(tau),
                "golden_answered": golden_answered,
                "golden_total": len(golden_sims),
                "golden_share": golden_share,
                "oos_refused": oos_refused,
                "oos_total": len(oos_sims),
                "oos_share": oos_share,
                "combined_correct": golden_answered + oos_refused,
                "combined_total": len(golden_sims) + len(oos_sims),
                "combined_rate": combined_rate,
            }
        )

    # Highest combined rate; on ties, choose the lower threshold (-r["threshold"])
    best_row = max(
        sweep_rows,
        key=lambda r: (round(r["combined_rate"], 12), -r["threshold"]),
    )
    chosen_tau = best_row["threshold"]

    # Demonstrate exact refusal behavior on an OOS question using answer()
    oos_below_tau = next(
        (
            item["question"]
            for item in oos_qs
            if get_top_dense_cosine_similarity(
                item["question"],
                collection=bundle["collection"],
                embedder=bundle["embedder"],
            )
            < chosen_tau
        ),
        None,
    )

    if oos_below_tau is not None:
        sample_oos_q = oos_below_tau
        sample_guardrail_res = answer(sample_oos_q, similarity_threshold=chosen_tau)
    else:
        sample_oos_q = min(
            (item["question"] for item in oos_qs),
            key=lambda q: get_top_dense_cosine_similarity(
                q,
                collection=bundle["collection"],
                embedder=bundle["embedder"],
            ),
        )
        demo_tau = (
            get_top_dense_cosine_similarity(
                sample_oos_q,
                collection=bundle["collection"],
                embedder=bundle["embedder"],
            )
            + 1e-4
        )
        sample_guardrail_res = answer(sample_oos_q, similarity_threshold=demo_tau)

    assert sample_guardrail_res["refused"] is True
    assert sample_guardrail_res["answer"] == OOS_REFUSAL_TEXT

    sweep_table = [
        "| Threshold (`τ`) | Golden Answered (`16`) | Golden Answered Share | OOS Refused (`8`) | OOS Refused Share | Combined Correct-Behaviour Rate (`24`) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sweep_rows:
        marker = " **(selected)**" if r["threshold"] == chosen_tau else ""
        sweep_table.append(
            f"| `{r['threshold']:.2f}`{marker} | "
            f"{r['golden_answered']}/{r['golden_total']} | {r['golden_share']:.4f} | "
            f"{r['oos_refused']}/{r['oos_total']} | {r['oos_share']:.4f} | "
            f"{r['combined_correct']}/{r['combined_total']} ({r['combined_rate']:.4f}) |"
        )

    oos_table = [
        "| QID | Domain | Top Dense Cosine Similarity (`1 - dist`) | Question |",
        "|:---|:---|---:|:---|",
    ]
    for item in oos_sims:
        q_esc = item["question"].replace("|", "\\|")
        oos_table.append(
            f"| `{item['qid']}` | `{item['domain']}` | {item['top_sim']:.4f} | {q_esc} |"
        )

    section_md = "\n".join(
        [
            "## Task 4 — Grounded Answers & Similarity-Threshold Guardrail",
            "",
            f"- **Prompt & Best Retriever:** `prompts/rag_answer.txt` formats the policy-assistant role, strict grounding instruction, top-3 context from the best Task 3 retriever (`{bundle['best_key']}`), and customer question.",
            f"- **Guardrail Rule:** Before generation, top dense cosine similarity (`1 - distance` from the cosine Chroma collection) is compared against threshold `τ`; if `< τ`, `answer()` immediately returns `{OOS_REFUSAL_TEXT}` without invoking the LLM.",
            f"- **Selected Threshold:** `τ = {chosen_tau:.2f}` (combined correct-behaviour rate = `{best_row['combined_correct']}/{best_row['combined_total']} = {best_row['combined_rate']:.4f}`, breaking ties in favor of the lower threshold).",
            f"- **Why Extremes Are Harmful:** A threshold that is **too high** causes false refusals—blocking valid in-scope customer questions whose phrasing differs slightly from the policy text (lower golden answer rate and poor self-service resolution). A threshold that is **too low** allows near-domain out-of-scope queries (which still share food-delivery vocabulary like *deliver*, *order*, or *payment*) to bypass the guardrail, increasing latency and risking hallucinated or over-extrapolated responses from loosely related policies.",
            "",
            "### Threshold Sweep Results (`0.25` to `0.50`)",
            "",
            *sweep_table,
            "",
            "### Out-of-Scope Evaluation Set (`data/oos_questions.json`)",
            "",
            *oos_table,
        ]
    )

    target_report = report_path or REPORT_PATH
    _upsert_report_section(target_report, "PARTD_TASK4", section_md)

    print(
        f"Part D Task 4 complete | chosen_threshold={chosen_tau:.2f} | "
        f"golden_answered={best_row['golden_answered']}/{best_row['golden_total']} | "
        f"oos_refused={best_row['oos_refused']}/{best_row['oos_total']} | "
        f"combined={best_row['combined_rate']:.4f}"
    )
    return {
        "chosen_threshold": chosen_tau,
        "best_row": best_row,
        "sweep_rows": sweep_rows,
        "golden_sims": golden_sims,
        "oos_sims": oos_sims,
        "report_path": str(target_report),
    }