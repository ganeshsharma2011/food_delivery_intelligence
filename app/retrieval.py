# ==================================================
# Script Name : retrieval.py
# Owner       : Ganesh Sharma
# Purpose     : Index policies and compare four retrieval strategies
# Used In     : Part D support assistant and Part E reusable retrieval
# ==================================================

import json  # Saves the selected embedding backend with the local index.
import re  # Tokenizes question and policy text for BM25.
from pathlib import Path  # Builds paths relative to this repository.
import chromadb  # Stores and searches persistent policy embeddings.
from chromadb.errors import NotFoundError  # Handles the expected first-build collection state only.
import joblib  # Saves the fitted TF-IDF fallback for later queries.
import numpy as np  # Checks and normalizes embedding vectors.
from rank_bm25 import BM25Okapi  # Provides lexical policy retrieval.
from sklearn.feature_extraction.text import TfidfVectorizer  # Provides the allowed embedding fallback.
from sklearn.preprocessing import normalize  # Ensures fallback vectors have unit length.

ROOT_DIR = Path(__file__).resolve().parents[1]  # Finds the repository root.
POLICY_PATH = ROOT_DIR / "data" / "help_center.json"  # Points to the supplied policies.
STORE_PATH = ROOT_DIR / "chroma_store"  # Keeps the generated index outside tracked source files.
COLLECTION_NAME = "food_delivery_policies"  # Gives the policy collection one stable name.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # Uses the blueprint's recommended embedder.
EMBEDDER = None  # Holds one local model instance when available.
VECTORIZER = None  # Holds the saved TF-IDF fallback when needed.
COLLECTION = None  # Holds one persistent collection instance.
POLICIES = []  # Holds policy metadata and indexed text.
BM25 = None  # Holds the lexical search index.
BACKEND = {"name": "uninitialized", "reason": "Index has not been built"}  # Reports the measured encoder.
EMBEDDING_CHECKS = {"finite_values": False, "unit_normalized": False}  # Records the actual embedding assertions.
RERANKER = None  # Holds one local cross-encoder instance when available.
RERANKER_STATE = {"available": False, "reason": "Not attempted"}  # Records the actual reranking backend.


def load_policies():  # Reads and verifies the supplied policy records.
    policies = json.loads(POLICY_PATH.read_text(encoding="utf-8"))  # Reads the original JSON list.
    _validate_policies(policies)  # Checks the assignment's document requirements.
    return policies  # Returns the validated source data.


def _validate_policies(policies):  # Checks count, unique identifiers, and non-empty policy text.
    assert len(policies) == 18, f"Expected 18 policies, got {len(policies)}."  # Checks the blueprint dataset count.
    assert len({item["doc_id"] for item in policies}) == len(policies), "Policy IDs must be unique."  # Prevents duplicate IDs.
    assert all(item.get("text") and item["doc_id"].startswith("ZPOL-") for item in policies), "Policy ID or text is invalid."  # Checks required fields.


def make_indexed_text(policies):  # Keeps policy identifiers visible in all retrieval strategies.
    for item in policies: item["indexed_text"] = f"{item['doc_id']}: {item['text']}"  # Applies the required exact format.
    return policies  # Returns policies with their retrieval text.


def _load_sentence_model(local_only=False):  # Allows the API to use only cached files.
    from sentence_transformers import SentenceTransformer  # Imports the model library on demand.
    return SentenceTransformer(EMBEDDING_MODEL, device="cpu", local_files_only=local_only)


def _prepare_tfidf():  # Creates the fallback vocabulary and local cache folder.
    global VECTORIZER  # Shares the fitted fallback with query encoding.
    STORE_PATH.mkdir(parents=True, exist_ok=True)  # Creates the local cache before saving its vocabulary.
    VECTORIZER = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2))  # Keeps IDs, letters, digits, and bigrams.


def _save_tfidf():  # Persists the fallback vocabulary for later queries.
    joblib.dump(VECTORIZER, STORE_PATH / "tfidf.joblib")  # Persists the vocabulary for later query encoding.


def _fit_tfidf(texts):  # Fits and normalizes the permitted fallback embeddings.
    _prepare_tfidf()  # Prepares its vocabulary and cache folder.
    vectors = normalize(VECTORIZER.fit_transform(texts)).toarray().astype(np.float32)  # Creates normalized dense vectors.
    _save_tfidf()  # Saves the fitted vocabulary.
    return vectors  # Returns one row per policy.


def _minilm_embeddings(texts):  # Encodes with the cached, recommended sentence model.
    global EMBEDDER, BACKEND  # Shares the loaded model and measured backend.
    EMBEDDER = _load_sentence_model()  # Loads the local model once.
    BACKEND = {"name": "minilm", "reason": "MiniLM sentence embeddings loaded successfully"}  # Records the actual model.
    return EMBEDDER.encode(texts, normalize_embeddings=True, convert_to_numpy=True)  # Uses normalized document vectors.


def create_embeddings(texts):  # Uses MiniLM when cached and otherwise reports the TF-IDF fallback.
    global BACKEND  # Shares the measured model or fallback details.
    try: vectors = _minilm_embeddings(texts)  # Uses normalized MiniLM vectors.
    except (ImportError, OSError, RuntimeError, ValueError) as error: vectors = _fit_tfidf(texts); BACKEND = {"name": "tfidf", "reason": f"MiniLM unavailable ({type(error).__name__}); TF-IDF fallback used"}  # Uses a concise fallback reason.
    return np.asarray(vectors, dtype=np.float32)  # Returns a consistent numeric matrix.


def _embedding_checks(vectors):  # Measures finite values and unit-length vectors.
    finite = bool(np.isfinite(vectors).all())  # Checks every embedding value.
    normalized = bool(np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6))  # Checks every vector norm.
    _assert_embedding_checks(finite, normalized)  # Rejects invalid or non-unit vectors.
    return {"finite_values": finite, "unit_normalized": normalized}  # Shares measured assertion results.


def _assert_embedding_checks(finite, normalized):  # Enforces finite-value and unit-length assertions.
    assert finite, "Embeddings contain non-finite numbers."  # Rejects invalid vector values.
    assert normalized, "Embeddings are not normalized."  # Rejects vectors that are not unit length.


def _validate_embedding_values(vectors, expected_count):  # Checks count, numeric values, and unit length.
    global EMBEDDING_CHECKS  # Saves the verification outcomes for reporting.
    assert vectors.ndim == 2 and vectors.shape[0] == expected_count, "Embedding count or dimensions are invalid."  # Checks one vector per policy.
    EMBEDDING_CHECKS.update(_embedding_checks(vectors))  # Records finite and unit-length checks.

def _check_embedding_dimension(vectors):  # Applies the model-specific dimension assertion.
    assert vectors.shape[1] > 0, "Embedding dimension must be positive."  # Rejects empty vector dimensions.
    if BACKEND["name"] == "minilm": assert vectors.shape[1] == 384, "MiniLM embeddings must have dimension 384."  # Checks the expected model size.


def validate_embeddings(vectors, expected_count):  # Checks embedding shape, values, and unit length.
    _validate_embedding_values(vectors, expected_count)  # Verifies count and normalized finite values.
    _check_embedding_dimension(vectors)  # Checks MiniLM's known output width.
    return int(vectors.shape[1])  # Reports the measured vector dimension.


def save_backend_config(dimension):  # Records how the persistent index was built.
    STORE_PATH.mkdir(parents=True, exist_ok=True)  # Creates only the local generated index folder.
    config = {**BACKEND, "model": EMBEDDING_MODEL if BACKEND["name"] == "minilm" else "TF-IDF", "dimension": dimension, "validation": EMBEDDING_CHECKS.copy()}  # Stores backend and assertion results.
    (STORE_PATH / "embedding_backend.json").write_text(json.dumps(config, indent=2), encoding="utf-8")  # Saves the selected method.
    return config  # Shares the saved configuration.


def _new_collection(client):  # Rebuilds the named collection with cosine distance.
    try: client.delete_collection(COLLECTION_NAME)  # Removes only this Part D collection before rebuilding.
    except NotFoundError: pass  # Allows the first build when the collection does not exist.
    return client.create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})  # Explicitly selects cosine distance.


def _create_persistent_collection():  # Opens the local database and creates a fresh named collection.
    client = chromadb.PersistentClient(path=str(STORE_PATH))  # Opens the local persistent store.
    return _new_collection(client)  # Replaces only the Part D collection.


def _add_policy_rows(collection, policies, vectors):  # Stores all policy text and category metadata.
    metadata = [{"category": item["doc_id"][5:7]} for item in policies]  # Extracts the two-letter policy category.
    collection.add(ids=[p["doc_id"] for p in policies], documents=[p["indexed_text"] for p in policies], embeddings=vectors.tolist(), metadatas=metadata)  # Adds the complete unique set.


def _activate_collection(collection):  # Shares the active persistent collection with search functions.
    global COLLECTION  # Updates the module's one shared collection.
    COLLECTION = collection  # Reuses this collection for every query.


def _verified_collection_count(collection, expected):  # Confirms all expected documents were stored.
    count = collection.count()  # Measures stored policies.
    assert count == expected, "The Chroma collection does not contain every policy."  # Prevents incomplete index builds.
    return count  # Returns the verified count.


def build_collection(policies, vectors):  # Stores each document, embedding, and category exactly once.
    collection = _create_persistent_collection()  # Rebuilds the cosine collection.
    _add_policy_rows(collection, policies, vectors)  # Adds the complete set of 18 policies.
    _activate_collection(collection)  # Shares the collection with search methods.
    return _verified_collection_count(collection, len(policies))  # Returns the actual stored document count.


def _set_query_backend(config):  # Stores the saved encoder configuration.
    global BACKEND  # Shares the selected embedding backend.
    BACKEND = config  # Makes the selected backend visible to reports.


def _restore_query_encoder(config, local_only=False):  # Restores the encoder used for the stored index.
    global EMBEDDER, VECTORIZER  # Shares the active query encoder.
    if config["name"] == "tfidf": VECTORIZER = joblib.load(STORE_PATH / "tfidf.joblib"); return  # Loads the fitted fallback vocabulary.
    EMBEDDER = _load_sentence_model(local_only)


def load_query_encoder(local_only=False):  # Loads the same backend used to create document vectors.
    config = json.loads((STORE_PATH / "embedding_backend.json").read_text(encoding="utf-8"))  # Reads the index's actual encoder.
    _restore_query_encoder(config, local_only)
    _set_query_backend(config)  # Mark the backend active only after loading succeeds.
    return config  # Returns the encoder configuration.


def encode_query(question):  # Creates one normalized query vector with the matching encoder.
    if BACKEND["name"] == "uninitialized": load_query_encoder()  # Loads backend details before the first search.
    if BACKEND["name"] == "tfidf": return normalize(VECTORIZER.transform([question])).toarray().astype(np.float32)  # Uses the stored TF-IDF vocabulary.
    return np.asarray(EMBEDDER.encode([question], normalize_embeddings=True, convert_to_numpy=True), dtype=np.float32)  # Uses normalized MiniLM output.


def _set_policy_search_data():  # Loads policy strings and fits the BM25 index once.
    global POLICIES, BM25  # Shares policy text and lexical search state.
    POLICIES = make_indexed_text(load_policies())  # Loads the same indexed text used in the vector collection.
    BM25 = BM25Okapi([_tokens(p["indexed_text"]) for p in POLICIES])  # Builds a single lexical index.


def _set_chroma_collection():  # Opens the built policy collection from persistent storage.
    global COLLECTION  # Shares the active vector collection.
    client = chromadb.PersistentClient(path=str(STORE_PATH))  # Opens the local policy store.
    COLLECTION = client.get_collection(COLLECTION_NAME)  # Requires the separate build step to have completed.


def initialize_retrieval(local_only=False):  # Loads the local collection and builds BM25.
    _set_chroma_collection()  # Opens the stored cosine index.
    _set_policy_search_data()  # Builds the matching lexical index.
    if BACKEND["name"] == "uninitialized": load_query_encoder(local_only)
    return {"count": COLLECTION.count(), "backend": BACKEND}  # Shares actual resource status.


def _tokens(text):  # Applies the required letter-and-digit tokenization.
    return re.findall(r"[a-z0-9]+", text.lower())  # Keeps tokens such as policy ID parts.


def _ensure_ready():  # Avoids repeated initialization on each assistant query.
    if COLLECTION is None or BM25 is None: initialize_retrieval()  # Loads resources once when needed.


def dense_search(question, top_k=10):  # Retrieves policies by normalized cosine embedding similarity.
    _ensure_ready()  # Makes sure the local index is available.
    result = COLLECTION.query(query_embeddings=encode_query(question).tolist(), n_results=min(top_k, COLLECTION.count()))  # Searches actual stored embeddings.
    return [{"doc_id": i, "text": d, "similarity": float(1 - s), "category": m["category"]} for i, d, s, m in zip(result["ids"][0], result["documents"][0], result["distances"][0], result["metadatas"][0])]  # Converts distance to similarity.


def bm25_search(question, top_k=10):  # Retrieves only policies with positive BM25 scores.
    _ensure_ready()  # Makes sure the lexical index is available.
    scores = BM25.get_scores(_tokens(question))  # Scores all indexed policy strings.
    ranked = sorted([(float(score), policy) for score, policy in zip(scores, POLICIES) if score > 0], key=lambda row: (-row[0], row[1]["doc_id"]))[:top_k]  # Sorts scores with stable ID ties.
    return [{"doc_id": p["doc_id"], "text": p["indexed_text"], "score": s, "category": p["doc_id"][5:7]} for s, p in ranked]  # Returns positive matches only.


def hybrid_search(question, top_k=10):  # Combines dense and BM25 rankings with reciprocal-rank fusion.
    dense = dense_search(question, 10)  # Retrieves the top ten dense matches.
    lexical = bm25_search(question, 10)  # Retrieves the top ten positive lexical matches.
    return _fuse_rankings(dense, lexical, top_k)  # Applies the specified RRF ranking.


def _rank_scores(dense, lexical):  # Adds both rank lists using the required reciprocal formula.
    scores = {}  # Stores each candidate's fused rank score.
    for rank, item in enumerate(dense, 1): scores[item["doc_id"]] = scores.get(item["doc_id"], 0.0) + 1 / (60 + rank)  # Adds dense rank contribution.
    for rank, item in enumerate(lexical, 1): scores[item["doc_id"]] = scores.get(item["doc_id"], 0.0) + 1 / (60 + rank)  # Adds BM25 rank contribution.
    return scores  # Gives absent documents no contribution from that list.


def _fuse_rankings(dense, lexical, top_k):  # Applies RRF with k=60 and deterministic ties.
    scores = _rank_scores(dense, lexical)  # Combines both rank lists.
    by_id = {p["doc_id"]: p for p in POLICIES}  # Resolves candidates to their full policy text.
    ranked = sorted(scores.items(), key=lambda row: (-row[1], row[0]))[:top_k]  # Sorts score first and ID second.
    return [{"doc_id": i, "text": by_id[i]["indexed_text"], "score": s, "category": i[5:7]} for i, s in ranked]  # Returns unique fused candidates.


def reranked_search(question, top_k=10):  # Reorders only the hybrid candidate set.
    candidates = hybrid_search(question, 10)  # Uses hybrid retrieval as the fixed candidate pool.
    return _cross_encoder_order(question, candidates, top_k)  # Uses a cached cross-encoder or the documented fallback.


def _cross_encoder_order(question, candidates, top_k):  # Scores candidates without introducing new documents.
    try: return _model_rerank(question, candidates, top_k)  # Uses the recommended model only if cached.
    except (ImportError, OSError, RuntimeError, ValueError) as error: return _fallback_rerank(error, candidates, top_k)  # Keeps hybrid order and records the reason.


def _fallback_rerank(error, candidates, top_k):  # Records one concise unchanged-hybrid fallback status.
    if RERANKER_STATE["reason"] == "Not attempted": RERANKER_STATE.update({"available": False, "reason": f"Cross-encoder unavailable ({type(error).__name__}); hybrid ranking retained"})  # Stores failure once.
    return candidates[:top_k]  # Does not claim a reranking gain.


def _model_rerank(question, candidates, top_k):  # Runs the local cross-encoder over hybrid results.
    model = _load_reranker()  # Reuses one cached cross-encoder.
    pairs = [(question, item["text"]) for item in candidates]  # Creates the requested question-policy pairs.
    scores = model.predict(pairs)  # Measures each candidate's relevance.
    return [dict(item, rerank_score=float(score)) for item, score in sorted(zip(candidates, scores), key=lambda row: (-float(row[1]), row[0]["doc_id"]))[:top_k]]  # Sorts by score then ID.


def _load_reranker(local_only=False):  # Loads the cross-encoder once.
    global RERANKER, RERANKER_STATE  # Shares one model and its measured status.
    if RERANKER_STATE["reason"] != "Not attempted" and not RERANKER_STATE["available"]: raise RuntimeError(RERANKER_STATE["reason"])  # Avoids repeating a failed model load.
    if RERANKER is None: RERANKER = _create_reranker(local_only); RERANKER_STATE.update({"available": True, "reason": "Cross-encoder loaded successfully"})  # Loads and records it once.
    return RERANKER  # Reuses the loaded model for all questions.


def _create_reranker(local_only=False):  # Loads the recommended CPU cross-encoder.
    from sentence_transformers import CrossEncoder  # Imports the optional reranker only when needed.
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu", local_files_only=local_only)


def prepare_cached_reranker():
    try:
        _load_reranker(local_only=True)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        _fallback_rerank(error, [], 0)


def _query_category(category, question):  # Runs a metadata-filtered query and formats its scores.
    _ensure_ready()  # Makes sure the collection exists.
    result = COLLECTION.query(query_embeddings=encode_query(question).tolist(), n_results=5, where={"category": category})  # Filters by exact category metadata.
    return [{"doc_id": i, "similarity": float(1 - d), "category": m["category"]} for i, d, m in zip(result["ids"][0], result["distances"][0], result["metadatas"][0])]  # Converts distance values for display.


def category_query(category="RF", question="How do refunds work?"):  # Demonstrates Chroma metadata filtering.
    rows = _query_category(category, question)  # Retrieves only the requested category.
    assert all(row["category"] == category for row in rows), "Category-filtered query returned another category."  # Verifies the filter.
    return rows  # Returns checked query results.


def reranker_status():  # Reports whether cross-encoder ranking actually ran.
    return dict(RERANKER_STATE)  # Returns a copy of the measured status.


def retriever_functions():  # Returns the four comparable retrievers by report label.
    return {"Dense": dense_search, "BM25": bm25_search, "Hybrid": hybrid_search, "Re-ranked": reranked_search}  # Shares the public search functions.
